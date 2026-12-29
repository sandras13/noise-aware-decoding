"""The two small networks of the estimator, random segments to train them, and the choice of the qubit states. The physics steps
between the networks and the training loop are in the notebook."""
import itertools
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from .chip import SEGMENTS, TIMES, cfg
from .simulator import BATCH_OF, GPU, SETTINGS, Simulator, simulator_of, tensor, to_x

class FirstGuess(nn.Module):
    """Measured frequencies -> (values, log variances, evidence for hidden effects) of all parameters of a segment.
    All settings share one compression of their signals; then two small layers."""

    def __init__(self, shape, squeeze=8, width=32):
        super().__init__()
        self.shape, seg = shape, SEGMENTS[shape]
        self.sizes = [seg.n_par, seg.n_par, seg.n_hidden]                       # of the three answers
        signals = (2 ** seg.n - 1) * len(TIMES)                                 # per setting
        self.squeeze = nn.Parameter(torch.linalg.qr(torch.randn(signals, squeeze))[0])
        self.first = nn.Linear(len(SETTINGS[shape]) * squeeze + 1 + seg.n, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
                                     for _ in range(2)])
        self.last = nn.Linear(width, sum(self.sizes))
        for p in self.last.parameters(): p.data *= 0.05                         # starts close to zero

    def forward(self, data, readout, amount):
        """data (B, settings, times, outcomes). readout (B, qubits): readout errors. amount (B,): shots relative to the
        standard number."""
        sim = simulator_of(self.shape)
        signals = (data @ (sim.hadamard * 2 ** sim.m))[..., 1:]                 # averages of products of measured bits
        # readout errors shrink these averages; undo that
        measured = tensor(sim.subsets[1:])                                      # (products, qubits): 1 if the qubit is part of it
        shrink = torch.stack([torch.where(measured[:, q] > 0, 1 - 2 * readout[:, q, None], 1.0) for q in range(sim.m)]).prod(0)
        signals = (signals / shrink[:, None, None]).flatten(2)
        # settings with more shots are more precise, so they count more
        signals = signals * (sim.shots * len(sim.settings)).sqrt()[:, None] * 0.3
        h = self.first(torch.cat([(signals @ self.squeeze).flatten(1), amount.log()[:, None], readout * 20], 1))
        for block in self.blocks: h = h + block(h)
        return self.last(h).split(self.sizes, 1)


class Correction(nn.Module):
    """Result of the physics steps -> corrected (values, log variances, evidence for hidden effects).
    One small network is used for every parameter of a segment. It sees the parameter's own fit result (value, value /
    uncertainty, uncertainty), its kind, and a summary of all other parameters, kind by kind. Sharing keeps it small, so
    that few training segments are enough."""

    def __init__(self, shape, width=32, summary=8, rounds=2):
        super().__init__()
        seg = SEGMENTS[shape]
        self.P, self.n_std, kinds = seg.n_par, seg.n_std, len(seg.at)
        kind = torch.zeros(self.P, kinds)
        for i, s in enumerate(seg.at.values()): kind[s, i] = 1
        self.register_buffer("kind", kind, persistent=False)
        self.register_buffer("mean", (kind / kind.sum(0).clamp(min=1)).T, persistent=False)
        self.first = nn.Linear(5 + kinds, width)
        self.own = nn.Parameter(torch.zeros(self.P, width))                     # small personal offset of every parameter
        self.squeeze = nn.ModuleList([nn.Linear(width, summary) for _ in range(rounds)])
        wide = width + summary * kinds
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(wide), nn.Linear(wide, width), nn.GELU(), nn.Linear(width, width))
                                     for _ in range(rounds)])
        self.last = nn.Linear(width, 3)
        self.direct = nn.Linear(3 * self.P + 2, 3 * self.P - self.n_std)        # plain linear path
        for p in self.last.parameters(): p.data *= 0.05                         # start close to zero, and at zero
        for p in self.direct.parameters(): p.data *= 0

    def forward(self, f):
        """f: result of `fit` in the notebook"""
        extra, B, P = f["extra"], len(f["extra"]), self.P
        # own: the three numbers of each parameter. whole: misfit and number of shots, the same for all
        own, whole = extra[:, :3 * P].reshape(B, 3, P).transpose(1, 2), extra[:, None, 3 * P:].expand(B, P, 2)
        h = nn.functional.gelu(self.first(torch.cat([own, whole, self.kind.expand(B, -1, -1)], 2)) + self.own)
        for squeeze, block in zip(self.squeeze, self.blocks):
            # every parameter sends a short summary; averages per kind go back to everyone
            others = (self.mean @ squeeze(h)).flatten(1)[:, None].expand(B, P, -1)
            h = h + block(torch.cat([h, others], 2))
        o = self.last(h)
        o = torch.cat([o[..., 0], o[..., 1], o[:, self.n_std:, 2]], 1) + self.direct(extra)
        shift, widen, there = o.split([P, P, P - self.n_std], 1)
        return f["best"] + (4 * f["sigma"] * shift).clamp(-3, 3), 2 * torch.log(f["sigma"]) + 2 * widen, 2 * there


# ================================================================ only for training
# (initial states with pulses, settings) at most
SETTINGS_WANTED = dict(line=(14, 34), plaquette=(16, 36), star=(16, 38))


def uniform(shape, a, b, log=False):
    """Random numbers between a and b. log: evenly spread on a log scale"""
    if log: return uniform(shape, np.log(a), np.log(b)).exp()
    return torch.rand(shape, device=GPU) * (b - a) + a


# ---------------------------------------------------------------- random segments
def random_segments(name, B, hidden=0.15):
    """Random parameters, wider than on the chip, so that the networks also know unusual segments. hidden: probability of
    every hidden effect."""
    n, c = SEGMENTS[name].n, SEGMENTS[name].counts
    maybe = lambda k, v: torch.where(torch.rand(B, k, device=GPU) < hidden, v, torch.zeros(1, device=GPU))
    T1, share = uniform((B, n), 20, 900, log=True), uniform((B, n), 0.1, 0.97)        # share: T2 / (2 T1)
    return dict(
        delta=uniform((B, n), -0.025, 0.025), chi=uniform((B, c["chi"]), 3e-4, 0.01, log=True), T1=T1, Tp=2 * T1 * share / (1 - share),
        J=maybe(c["J"], uniform((B, c["J"]), 0.0015, 0.03, log=True)), G=maybe(c["G"], uniform((B, c["G"]), 3e-4, 7e-3, log=True)),
        xi=maybe(c["xi"], uniform((B, c["xi"]), 0.02, 0.15)), kappa=maybe(c["kappa"], uniform((B, c["kappa"]), 0.0015, 0.025, log=True)))


@torch.no_grad()
def training_segments(name, total, seed):
    """Random segments with realistic errors: probabilities, true x, readout errors"""
    torch.manual_seed(seed)
    seg, B, n, out = SEGMENTS[name], BATCH_OF[name], SEGMENTS[name].n, []
    drift = lambda d, t: [(d + cfg.JITTER * torch.randn_like(d), t * torch.exp(cfg.T1_SPREAD * torch.randn_like(t)))
                          for _ in range(cfg.BLOCKS)]
    for group in range(-(-total // B)):
        p, partner = random_segments(name, B), None
        strong = group % 4 == 0                             # exchange needs small time steps, so it gets its own batches
        p["J"] = p["J"] if strong else torch.zeros_like(p["J"])
        if strong:
            strength = uniform((B,), 0.0015, 0.03, log=True)
            p["J"][torch.arange(B, device=GPU), torch.randint(len(seg.couplers), (B,), device=GPU)] = strength
        attached = int(torch.randint(n, (1,))) if group % 4 in (0, 1) and group % 8 < 4 else None
        blocks, gate = drift(p["delta"], p["T1"]), 1 + cfg.GATE_SPREAD * torch.randn(B, n, device=GPU)
        heat, readout = uniform((B, n), *cfg.HEAT_ON_CHIP, log=True), uniform((B, n), 0.003, 0.06, log=True)
        truth = dict(p, delta=torch.stack([d for d, _ in blocks]).mean(0), T1=1 / torch.stack([1 / t for _, t in blocks]).mean(0))
        if attached is not None:
            t = uniform((B,), 30, 600, log=True)
            rarely = lambda v: torch.where(torch.rand(B, device=GPU) < 0.1, v, 0.0)
            partner = dict(
                J=uniform((B,), 0.0015, 0.03, log=True), chi=uniform((B,), 3e-4, 0.008, log=True),
                G=rarely(uniform((B,), 3e-4, 7e-3, log=True)), xi=rarely(uniform((B,), 0.02, 0.15)),
                blocks=drift(uniform((B,), -0.02, 0.02), t), Tp=t * uniform((B,), 0.4, 4, log=True),
                heat=uniform((B,), *cfg.HEAT_ON_CHIP, log=True))
            on = torch.eye(n, device=GPU)[attached]         # what the segment sees of the partner's ZZ and dephasing
            truth["delta"] = truth["delta"] + on * partner["chi"][:, None] / 2
            truth["Tp"] = 1 / (1 / p["Tp"] + 2 * on * partner["G"][:, None])
        small_steps = bool((p["J"] > 1e-3).any()) or partner is not None
        probs = simulator_of(name, attached).run(p, readout, small_steps, blocks, gate, heat, partner)
        out.append((probs.half().cpu(), to_x(seg, truth).cpu(), readout.cpu()))
    order = torch.randperm(len(out) * B)[:total]
    return tuple(torch.cat(a)[order] for a in zip(*out))


def shot_noise(p, name, amount):
    """Shot noise (Gaussian version). amount (B,): shots relative to the standard number."""
    p = p.to(GPU).float().clamp(min=0)
    shots = simulator_of(name).shots[None, :, None, None] * cfg.TOTAL_SHOTS * amount[:, None, None, None]
    e = torch.randn_like(p) * (p / shots).sqrt()
    return p + e - p * e.sum(-1, keepdim=True)


# ---------------------------------------------------------------- which qubit states and readouts?
def design(name, draws=6, seed=0):
    """Chooses the settings with the largest Fisher information: many candidates, optimal shares of the shots, then keep the
    most useful ones."""
    seg, rng, (n_starts, n_settings) = SEGMENTS[name], np.random.default_rng(seed), SETTINGS_WANTED[name]
    torch.manual_seed(seed)
    states = ["".join(s) for s in itertools.product("01+", repeat=seg.n)]
    if len(states) >= 60: states = sorted(set(rng.choice(states, 70, replace=False)) | {c * seg.n for c in "+10"})
    pick = lambda c: rng.choice(list("XY" if c == "+" or rng.random() < 0.15 else "ZZXY"))
    candidates = [(s, driven, b, 1.0) for s in states for driven in [()] + [(m,) for m in seg.measure]
                  for b in sorted({"".join(pick(c) for c in s) for _ in range(6)} | {"Z" * seg.n})]
    start_of = [(s, d) for s, d, *_ in candidates]

    # Fisher information of every candidate, for a few random segments: how much one shot tells about the parameters
    x = to_x(seg, random_segments(name, draws, 0.3))
    x[:, seg.n_std:] = x[:, seg.n_std:].clamp(min=0.1)
    readout, info = torch.full((draws, seg.n), 0.015, device=GPU), [[] for _ in range(draws)]
    for k in range(0, len(candidates), 60):
        sim = Simulator(name, candidates[k:k + 60])
        for d in range(draws):
            p, D = sim.slopes(x[d:d + 1], readout[d:d + 1], True)
            info[d].append(torch.einsum("pstk,qstk->spq", D[0] / p[0].clamp(min=1e-5), D[0]).cpu())
    info = torch.stack([torch.cat(i).double() for i in info], 1)                # (candidates, draws, parameters, parameters)

    def shares(keep, steps=150):
        """Shares of the shots that make the parameters as certain as possible, and the average log uncertainty"""
        # start with equal shares; settings that reduce the uncertainty most get more, again and again
        w = torch.zeros(len(candidates), dtype=torch.double)
        w[keep] = 1 / len(keep)
        for _ in range(steps):
            C = torch.linalg.inv(cfg.TOTAL_SHOTS * torch.einsum("c,cdpq->dpq", w, info) + torch.eye(seg.n_par))
            gain = torch.einsum("dkp,cdpq,dqk->cdk", C, info, C) / torch.diagonal(C, dim1=1, dim2=2)
            gain = gain.mean((1, 2))
            w = w * (gain / (w * gain).sum()) ** 0.7
            w = w / w.sum()
        return w, float(torch.diagonal(C, dim1=1, dim2=2).log().mean() / 2)

    # first with all candidates, then only with the most useful initial states, then only with the most useful settings
    w, best = shares(np.arange(len(candidates)))
    total = defaultdict(float)
    for k, v in enumerate(w.tolist()): total[start_of[k]] += v
    chosen = set(sorted(total, key=total.get)[-n_starts:])
    w, _ = shares([k for k in range(len(candidates)) if start_of[k] in chosen])
    w, final = shares(torch.argsort(w)[-n_settings:].numpy())
    keep = torch.nonzero(w > 0.004)[:, 0].tolist()
    print(f"{name}: {len(keep)} settings with {len({start_of[k] for k in keep})} start states; "
          f"average log uncertainty {final:.3f} (all {len(candidates)} candidates: {best:.3f})")
    return [(*candidates[k][:3], round(float(w[k] / w[keep].sum()), 4)) for k in keep]

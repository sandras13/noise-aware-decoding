"""The simulated measurements (measure_segments) and the simulator behind them, one for all segment shapes. It follows the density matrices of many segments at once on the graphics chip.

* Frequencies, ZZ, ZZZ and dephasing only multiply each entry of the density matrix, so they are exact.
* Relaxation and exchange mix a few entries.
* Short steps alternate between the two. Largest difference to an exact solver: 0.012 in any probability for strong
  exchange, 0.0004 otherwise."""
import itertools
from collections import defaultdict
from functools import lru_cache, reduce

import numpy as np
import torch

from .chip import CENTRE, LOGS, N_GATES, SCALE, SEGMENTS, TIMES, UNIT, cfg

GPU = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
KET = {"0": [1, 0], "1": [0, 1], "+": [2 ** -0.5, 2 ** -0.5]}
BATCH_OF = dict(line=512, plaquette=128, star=32)           # segments simulated at once
# {shape: [(initial state, driven qubits, basis of every qubit, share of the shots)]}, filled in the notebook
SETTINGS = {}


def tensor(a, dtype=torch.float32): return torch.as_tensor(np.asarray(a), dtype=dtype, device=GPU)


@lru_cache(maxsize=None)
def simulator_of(name, attached=None):
    """The simulator of one shape for the measurement settings in use"""
    return Simulator(name, SETTINGS[name], attached)


class Simulator:
    """Simulates many segments of one shape for a list of settings. attached: number of the segment qubit that has an
    exchange partner outside; the partner becomes one more qubit, which is not measured. rho[i, j] is stored as real and
    imaginary part."""

    def __init__(self, name, settings, attached=None):
        self.seg, self.settings, self.attached = SEGMENTS[name], settings, attached
        self.m = m = self.seg.n                                                 # measured qubits
        self.n = n = m + (attached is not None)                                 # simulated qubits
        self.couplers, D = self.seg.couplers + ([] if attached is None else [(attached, m)]), 2 ** n
        self.shots = tensor([share for *_, share in settings])
        bit = np.array([[(i >> (n - 1 - q)) & 1 for q in range(n)] for i in range(D)])
        self.z = z = 1 - 2 * bit
        flip = lambda *qs: np.arange(D) ^ sum(1 << (n - 1 - q) for q in qs)
        self.differ = tensor(bit[:, None] != bit[None])
        self.flip = [tensor(flip(q), torch.long) for q in range(n)]
        self.swap = [(tensor(flip(a, b), torch.long), tensor(bit[:, a] != bit[:, b])) for a, b in self.couplers]

        # settings that differ only in the readout share one simulation
        self.starts = list(dict.fromkeys((s, d) for s, d, *_ in settings))
        self.which = tensor([self.starts.index((s, d)) for s, d, *_ in settings], torch.long)
        kets = [reduce(np.kron, [KET[c] for c in s + "0" * (n - m)]) for s, _ in self.starts]
        self.rho0 = tensor([np.outer(k, k) for k in kets])

        # average of every product of Pauli operators that a setting measures: sum over i of phase[i] rho[i, i ^ flipped]
        self.subsets = list(itertools.product((0, 1), repeat=m))
        cells, phases = [], []
        for _, _, basis, _ in settings:
            for s in self.subsets:
                on = [q for q in range(m) if s[q]]
                phase = np.ones(D, complex)
                for q in on: phase = phase * {"X": 1, "Z": z[:, q], "Y": 1j * z[:, q]}[basis[q]]
                cells.append(np.arange(D) * D + flip(*[q for q in on if basis[q] != "Z"]))
                phases.append(phase)
        shape = (len(settings), len(self.subsets), D)
        self.cells, phases = tensor(np.reshape(cells, shape), torch.long), np.reshape(phases, shape)
        self.re, self.im = tensor(phases.real), tensor(phases.imag)
        self.hadamard = tensor([[(-1) ** sum(a * b for a, b in zip(s, o)) for s in self.subsets] for o in self.subsets]) / 2 ** m

    def run(self, p, readout, small_steps, blocks=None, gate=None, heat=None, partner=None, more_z={}):
        """Probabilities (B, settings, times, outcomes) of B segments with parameters p {type: (B, count)} in µs and MHz.
        That is all the estimator knows. Only the simulated experiment uses the rest:
        blocks [(delta, T1)]: average over time blocks.   gate: angle of the X gates, 1 is perfect.   heat: population of |1>
        after a long wait.   partner: dict(J, chi, G, xi, blocks, Tp, heat) of the outside qubit.   more_z: extra
        {qubits: frequency} terms."""
        seg, m, far, total = self.seg, self.m, self.attached, 0
        join = lambda name, own: own if partner is None else torch.cat([own, partner[name][:, None]], 1)
        J, G, Tp = (join(name, p[name]) for name in ("J", "G", "Tp"))
        if heat is not None: heat = join("heat", heat)

        # X rotation of every qubit in every pulse: pi on the driven qubit, pi * xi on its neighbours
        angles = torch.zeros(len(readout), len(self.starts), self.n, device=GPU)
        for u, (_, driven) in enumerate(self.starts):
            for q in driven:
                turn = np.pi * (1.0 if gate is None else gate[:, q])
                angles[:, u, q] += turn
                for e, (source, target) in enumerate(seg.crosstalk):
                    if source == q: angles[:, u, target] += turn * p["xi"][:, e]
                if q == far: angles[:, u, m] = turn * partner["xi"]

        # one simulation per time block, then the average
        blocks = blocks or [(p["delta"], p["T1"])]
        for k, (delta, T1) in enumerate(blocks):
            z = ({(q,): delta[:, q] for q in range(m)} | {c: p["chi"][:, e] / 2 for e, c in enumerate(seg.couplers)}
                 | {path: p["kappa"][:, i] / 2 for i, path in enumerate(seg.paths)})
            # extra terms may name a pair in the other order
            for qs, f in more_z.items():
                qs = qs if qs in z else qs[::-1]
                z[qs] = z.get(qs, 0) + f
            if partner is not None:
                far_delta, far_T1 = partner["blocks"][k]
                T1 = torch.cat([T1, far_T1[:, None]], 1)
                z[(m,)] = z.get((m,), 0) + far_delta
                z[(far, m)] = z.get((far, m), 0) + partner["chi"] / 2
            down, up = (1 / T1, 0 * T1) if heat is None else ((1 - heat) / T1, heat / T1)
            e = self.expectations(z, down, up, 1 / Tp, G, J, angles, small_steps)
            for q in range(m):                                                  # readout errors shrink the averages
                e = e * torch.where(tensor([s[q] for s in self.subsets]) > 0, 1 - 2 * readout[:, q, None, None, None], 1.0)
            total = total + e @ self.hadamard.T / len(blocks)
        return total

    def slopes(self, x, readout, small_steps, h=4e-3):
        """Probabilities and their derivatives with respect to every parameter: (B, ...), (B, parameters, ...).
        x: parameters in network coordinates, see `to_x`"""
        B, P = x.shape
        X = (x[:, None] + torch.cat([torch.zeros(1, P, device=GPU), torch.eye(P, device=GPU) * h])).reshape(-1, P)
        p = self.run(from_x(self.seg, X), readout.repeat_interleave(P + 1, 0), small_steps)
        p = p.view(B, P + 1, *p.shape[1:])
        return p[:, 0], (p[:, 1:] - p[:, :1]) / h

    def expectations(self, z_terms, down, up, pure, pair_rates, J, angles, small_steps):
        """z_terms {qubits: (B,)}: H = pi f Z..Z.   down, up, pure (B, n): rates.   pair_rates, J (B, couplers).
        angles (B, starts, n): X rotation of a pulse.   small_steps: needed for strong exchange (above about 0.001 MHz).
        Returns (B, settings, times, subsets)."""
        B, D, n = len(down), 2 ** self.n, self.n
        # frequencies and dephasing only multiply rho[i, j]: omega is its rotation, decay its loss
        energy = torch.zeros(B, D, device=GPU)
        for qs, f in z_terms.items(): energy = energy + np.pi * f[:, None] * tensor(np.prod(self.z[:, list(qs)], 1))
        omega = energy[:, :, None] - energy[:, None]
        decay = torch.einsum("ijq,bq->bij", self.differ, pure + (down + up) / 2)
        for e, (a, b) in enumerate(self.couplers):
            decay = decay + 2 * pair_rates[:, e, None, None] * (self.differ[..., a] != self.differ[..., b])
        # exchange is rare, so it is applied only to the segments k that have it on coupler e
        active = [(e, k) for e in range(len(self.couplers)) if len(k := torch.nonzero(J[:, e])[:, 0])]
        heated = bool((up > 0).any())

        def factors(h):
            """The entry-wise part for half a step and for a full step, and the mixing of a full step."""
            damp, half = torch.exp(-decay * h / 2), omega * h / 2
            c, s = damp * torch.cos(half), -damp * torch.sin(half)
            moved = (1 - torch.exp(-(down + up) * h)) / (down + up)
            turn = [(e, k, *(f(2 * np.pi * J[k, e] * h)[:, None, None, None] for f in (torch.cos, torch.sin))) for e, k in active]
            wide = lambda x: x[:, None, None, None, None, None]
            both = [(x[:, None], y[:, None]) for x, y in ((c, s), (c * c - s * s, 2 * c * s))]
            return both, wide(down * moved), wide(up * moved), turn

        def multiply(r, i, cs):
            c, s = cs
            return torch.addcmul(r * c, i, s, value=-1), torch.addcmul(i * c, r, s)

        def relax(r, i, d, u):
            """Moves |1><1| to |0><0|, heating the other way."""
            for q in range(n):
                left, right = 2 ** q, 2 ** (n - 1 - q)
                for x in (r, i):
                    x = x.view(B, -1, left, 2, right, left, 2, right)
                    one, zero = x[:, :, :, 1, :, :, 1], x[:, :, :, 0, :, :, 0]
                    moved = one * d[..., q, None][:, :, :, 0]
                    if heated: moved = moved - zero * u[..., q, None][:, :, :, 0]
                    zero += moved
                    one -= moved
            return r, i

        def exchange(r, i, turn):
            """Rotation between |01> and |10>, first on the left, then on the right."""
            for e, k, c, s in turn:
                w, on = self.swap[e]
                a, b = r[k], i[k]
                C, T = 1 + (c - 1) * on[:, None], s * on[:, None]
                a, b = C * a + T * b[:, :, w], C * b - T * a[:, :, w]
                C, T = 1 + (c - 1) * on, s * on
                a, b = C * a - T * b[..., w], C * b + T * a[..., w]
                r, i = r.index_copy(0, k, a), i.index_copy(0, k, b)
            return r, i

        def wait(r, i, steps, f, odd):
            (half, full), d, u, turn = f
            r, i = multiply(r, i, half)
            for k in range(steps):  # the order alternates, so that its errors cancel
                if (k + odd) % 2: r, i = relax(*exchange(r, i, turn[::-1]), d, u)
                else: r, i = exchange(*relax(r, i, d, u), turn)
                r, i = multiply(r, i, half if k == steps - 1 else full)
            return r, i

        # (cos, sin, flipped index) for every qubit that a pulse rotates
        turns = [(*(f(angles[..., q] / 2)[..., None, None] for f in (torch.cos, torch.sin)), self.flip[q])
                 for q in range(n) if (angles[..., q] != 0).any()]

        def pulse(r, i):
            for c, s, f in turns:
                r, i = c * r + s * i[:, :, f], c * i - s * r[:, :, f]
                r, i = c * r - s * i[..., f], c * i + s * r[..., f]
            return r, i

        def read_out(r, i):
            cells = self.cells.flatten(1)[None].expand(B, -1, -1)
            pick = lambda x: x.reshape(B, len(self.starts), -1)[:, self.which].gather(2, cells).view(B, *self.cells.shape)
            return (pick(r) * self.re - pick(i) * self.im).sum(-1)

        # main loop: wait until the next pulse or readout, read, pulse. r, i: real and imaginary part, (B, starts, D, D)
        # steps per unit of 2.5 µs, during and after the pulses
        early, late = (2, 1) if small_steps else (1, 0.5)
        f_early, f_late, f_one = factors(UNIT / early), factors(UNIT / late), factors(UNIT)
        r = self.rho0[None].repeat(B, 1, 1, 1)
        i = torch.zeros_like(r)
        out, now, odd = [], 0, 0
        for unit in sorted({round(t / UNIT) for t in TIMES} | set(range(1, N_GATES + 1))):
            gap, now = unit - now, unit
            long = int(late * gap)
            for steps, f in [(early * gap, f_early)] if unit <= N_GATES else [(long, f_late), (gap - int(long / late), f_one)]:
                if steps:
                    r, i = wait(r, i, steps, f, odd)
                    odd += steps
            if unit * UNIT in TIMES: out.append(read_out(r, i))
            if unit <= N_GATES: r, i = pulse(r, i)
        return torch.stack(out, 2)


# ---------------------------------------------------------------- parameters as one row of numbers, as the networks need them
def to_x(seg, p):
    """{type: (B, count)} in µs and MHz -> network coordinates (B, parameters)"""
    return torch.cat([((p[t].log() if t in LOGS else p[t]) - CENTRE[t]) / SCALE[t] for t in seg.counts], 1)


def from_x(seg, x):
    """The other way round"""
    values = {t: x[:, seg.at[t]] * SCALE[t] + CENTRE[t] for t in seg.counts}
    return {t: v.exp() if t in LOGS else v for t, v in values.items()}


# ================================================================ the simulated experiment
# The simulated measurements of a chip. They contain effects that the estimator does not know: drift between time blocks,
# imperfect X gates, heating, and a neighbour outside that swaps excitations with the segment. Then shot noise is added.
@torch.no_grad()
def measure_segments(dev, truth, plan):
    """Measured frequencies (settings, times, outcomes) of every segment of the plan, with shot noise. Neighbours outside a
    segment sit in |0>, so they shift frequencies and add dephasing."""
    a, rng, out = truth.average, np.random.default_rng(truth.seed), [None] * len(plan.segments)
    pure = lambda q: np.clip(1 / a.T2[q] - 0.5 / a.T1[q], 1e-7, None)           # rate of pure dephasing
    # sum of the ZZZ terms that touch exactly the qubits `on` of a group
    zzz = lambda q, *on: sum(v for path, v in a.kappa.items() if set(path) & set(q) == set(on))

    # 1. sort the segments into groups: equal shapes with equal surroundings are simulated together, which is much faster
    groups = defaultdict(list)
    for i, (name, q) in enumerate(plan.segments):
        # qubits outside that swap excitations with the segment: (strength, touched qubit of the segment, qubit outside)
        partners = [(a.J[c], k, j) for k, x in enumerate(q) for j in dev.neighbours[x]
                    if j not in q and a.J[c := dev.coupler[x, j]] > 0]
        _, attached, far = max(partners) if partners else (0, None, None)       # only the strongest partner is simulated
        strong = max(a.J[dev.coupler[q[u], q[v]]] for u, v in SEGMENTS[name].couplers) > 0
        groups[name, attached, strong].append((i, q, far))

    # batches that fit into the memory of the graphics chip
    size = lambda name, attached: BATCH_OF[name] // (4 if attached is not None else 1)
    batches = [(name, attached, members[k:k + size(name, attached)]) for (name, attached, _), members in groups.items()
               for k in range(0, len(members), size(name, attached))]
    for name, attached, members in batches:
        # 2. collect the noise parameters of these segments
        seg, Q, far = SEGMENTS[name], np.array([q for _, q, _ in members]), [j for *_, j in members]
        group = [[*q, *([] if j is None else [j])] for _, q, j in members]                      # all simulated qubits
        inside = np.array([[dev.coupler[q[u], q[v]] for u, v in seg.couplers] for q in Q])      # numbers of the couplers
        # for every qubit of a segment, the couplers that lead out of the segment
        outside = [[[c for j in dev.neighbours[x] if (c := dev.coupler[x, j]) not in own and j != partner] for x in q]
                   for (_, q, partner), own in zip(members, inside)]
        chi_out, G_out = (np.array([[values[c].sum() for c in row] for row in outside]) for values in (a.chi, a.G))

        # what the estimator tries to find
        p = dict(chi=tensor(a.chi[inside]), J=tensor(a.J[inside]), G=tensor(a.G[inside]), Tp=tensor(1 / (pure(Q) + 2 * G_out)),
                 xi=tensor([[a.xi.get((q[m], q[d]), 0) for m, d in seg.crosstalk] for q in Q]),
                 kappa=tensor([[a.kappa.get(dev.path.get(tuple(q[n] for n in t)), 0) for t in seg.paths] for q in Q.tolist()]))
        # what it does not know: extra Z terms from outside, drift between the time blocks, imperfect gates, heating
        more_z = {(n,): tensor(chi_out[:, n] / 2 + [zzz(q, q[n]) / 2 for q in group]) for n in range(seg.n)}
        more_z |= {c: tensor([zzz(q, q[c[0]], q[c[1]]) / 2 for q in group]) for c in itertools.combinations(range(len(group[0])), 2)}
        extra = dict(more_z=more_z, blocks=[(tensor(b.delta[Q]), tensor(b.T1[Q])) for b in truth.blocks],
                     gate=tensor(a.gate_scale[Q]), heat=tensor(a.heat[Q]), small_steps=bool((a.J[inside] > 1e-3).any()))

        if attached is not None:                            # the outside partner: its parameters and what its own neighbours do to it
            for n in range(seg.n):                          # it can touch a second qubit of the segment
                if n != attached:
                    more_z[n, seg.n] = more_z[n, seg.n] + tensor(
                        [a.chi[dev.coupler[q[n], q[-1]]] / 2 if (q[n], q[-1]) in dev.coupler else 0 for q in group])
            link = [dev.coupler[q[attached], q[-1]] for q in group]
            beyond = [[dev.coupler[q[-1], k] for k in dev.neighbours[q[-1]] if k not in q] for q in group]      # its own couplers
            shift = np.array([a.chi[c].sum() / 2 + zzz(q, q[-1]) / 2 for c, q in zip(beyond, group)])
            extra["small_steps"] |= bool((a.J[link] > 1e-3).any())
            extra["partner"] = dict(
                J=tensor(a.J[link]), chi=tensor(a.chi[link]), G=tensor(a.G[link]), heat=tensor(a.heat[far]),
                xi=tensor([a.xi.get((q[attached], q[-1]), 0) for q in group]),
                Tp=tensor(1 / (pure(far) + [2 * a.G[c].sum() for c in beyond])),
                blocks=[(tensor(b.delta[far] + shift), tensor(b.T1[far])) for b in truth.blocks])

        # 3. simulate, then add shot noise: draw the outcomes of the given number of shots
        probs = simulator_of(name, attached).run(p, tensor(dev.readout[Q]), **extra).cpu().double().numpy().clip(0)
        probs /= probs.sum(-1, keepdims=True)
        shots = [max(1, round(cfg.TOTAL_SHOTS * plan.amount * s[3])) for s in SETTINGS[name]]
        counts = np.stack([rng.multinomial(n, probs[:, s]) / n for s, n in enumerate(shots)], 1)
        for (i, *_), c in zip(members, counts): out[i] = c
    return out

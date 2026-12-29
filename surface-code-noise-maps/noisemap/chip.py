"""The chip: published values (ibm_device), all noise parameters (Chip), and the small segments that cover it."""
import itertools
from collections import defaultdict
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import networkx as nx
import numpy as np

# Numbers that several files share. The notebook changes them with `cfg.NAME = value`. Units: µs and MHz.
cfg = SimpleNamespace(
    # flaws of the experiment that the estimator does not know (assumed)
    GATE_SPREAD=0.005,              # X gates are off by about this fraction
    HEAT_ON_CHIP=(0.001, 0.02),     # population of |1> after a long wait
    BLOCKS=5,                       # time blocks of the calibration ...
    T1_SPREAD=0.1, JITTER=0.001,    # ... and the changes of T1 (fraction) and frequency between them
    # measurement
    TOTAL_SHOTS=3956,               # shots per waiting time in one round, shared by all settings (plan "lines")
    OVERHEAD=250.0)                 # µs per shot for reset and waiting


# ================================================================ chip
def ibm_device(name, source="snapshot"):
    """What is published about a chip. Qubits are nodes of a graph, couplers its edges. Like on a chessboard, one colour is
    the measure qubits, the other the data qubits."""
    if source == "live":
        from qiskit_ibm_runtime import QiskitRuntimeService
        backend = QiskitRuntimeService().backend(f"ibm_{name}")
    else:
        from qiskit_ibm_runtime import fake_provider
        backend = getattr(fake_provider, "Fake" + name.capitalize())()
    record, layout = backend.properties(), backend.configuration()
    n, two_qubit = layout.n_qubits, next(g for g in ("cz", "ecr", "cx") if g in layout.basis_gates)

    def read(function, *args):
        """IBM leaves some values out."""
        try: value = function(*args)
        except Exception: value = None
        return np.nan if value is None else value

    def per_qubit(function, worst):
        """A missing value counts as the worst on the chip."""
        x = np.array([read(function, q) for q in range(n)])
        return np.where(np.isnan(x), worst(x), x)

    errors = defaultdict(list)
    for a, b in layout.coupling_map:
        if (e := read(record.gate_error, two_qubit, [a, b])) < 0.5: errors[tuple(sorted((a, b)))].append(e)
    couplers = sorted(errors)
    neighbours = [[b if a == q else a for a, b in couplers if q in (a, b)] for q in range(n)]
    T1, T2 = (per_qubit(f, np.nanmin) * 1e6 for f in (record.t1, record.t2))
    # one fixed name for every path u - v - w, whichever end comes first
    path = {ends: (min(u, w), v, max(u, w)) for v in range(n) for u, w in itertools.combinations(neighbours[v], 2)
            for ends in ((u, v, w), (w, v, u))}
    length = lambda gate, q: read(record.gate_length, gate, q) * 1e6                                # µs
    t_measure = record.readout_length(0) * 1e6
    # diagonal coordinates used by the surface code; measure qubits have an even first coordinate
    coords = [(c - 1, r - 1) for c, r in layout.coords]                                             # (column, row)
    xy = [(r + c, r - c + max(c for c, _ in coords) + 1) for c, r in coords]
    return SimpleNamespace(
        name=name, n=n, coords=coords, xy=xy, at={place: q for q, place in enumerate(xy)},
        is_measure=np.array([x % 2 == 0 for x, _ in xy]), T1=T1, T2=np.minimum(T2, 1.98 * T1),
        readout=np.clip(per_qubit(record.readout_error, np.nanmax), 3e-4, 0.45), t_1q=length("x", 0),
        t_2q=np.nanmedian([length(two_qubit, list(pair)) for pair in layout.coupling_map]),
        t_measure=t_measure, shot_time=cfg.OVERHEAD + t_measure,
        couplers=couplers, cz=np.array([max(np.mean(errors[c]), 1e-5) for c in couplers]), neighbours=neighbours,
        coupler={pair: k for k, (a, b) in enumerate(couplers) for pair in ((a, b), (b, a))},        # number of a coupler
        path=path, paths=sorted(set(path.values())))


@dataclass
class Chip:
    """All Lindblad parameters of a chip. Used for the truth and for every map."""
    T1: np.ndarray                                  # per qubit
    T2: np.ndarray
    delta: np.ndarray
    chi: np.ndarray                                 # per coupler
    J: np.ndarray
    G: np.ndarray
    xi: dict = field(default_factory=dict)          # {(measure qubit, neighbour): value}
    kappa: dict = field(default_factory=dict)       # {path: value}
    gate_scale: np.ndarray = None                   # true chip only: X-gate angle relative to a perfect gate
    heat: np.ndarray = None                         # true chip only: population of |1> after a long wait

    def with_drift(self, T1, delta):
        """Same chip with other T1 and frequencies; pure dephasing stays the same."""
        pure = np.clip(1 / self.T2 - 0.5 / self.T1, 0, None)
        return replace(self, T1=T1, T2=1 / (0.5 / T1 + pure), delta=delta)

    def hidden(self, kind):
        """{place: strength} of one hidden effect (J, G, xi or kappa). Places are coupler numbers, qubit pairs or paths."""
        values = getattr(self, kind)
        return {k: v for k, v in (values.items() if isinstance(values, dict) else enumerate(values)) if v > 0}


# ================================================================ segments: small pieces of the chip that are measured on their own
HIDDEN = ["J", "G", "xi", "kappa"]
TIMES = np.array([2.5, 7.5, 15, 22.5, 27.5, 32.5, 40, 50, 62.5, 75, 100, 125, 150])        # waiting times, µs
UNIT, N_GATES = 2.5, 10  # an X gate on the driven qubits after each of the first 10 units of 2.5 µs

# The networks work with x = (value - CENTRE) / SCALE, roughly between -3 and 3. ZZ, T1 and Tp (pure dephasing time) on a log scale.
SCALE = dict(delta=0.01, chi=1.0, T1=1.0, Tp=1.0, J=0.01, G=0.002, xi=0.05, kappa=0.005)
CENTRE = dict(delta=0, chi=np.log(0.002), T1=np.log(250), Tp=np.log(300), J=0, G=0, xi=0, kappa=0)
LOGS = ("chi", "T1", "Tp")


def make_segment(name, n, couplers, measure):
    """couplers: pairs of qubits. measure: its measure qubits. The parameters of a segment are stored in one row,
    sorted by type; `at` says where each type stands."""
    near = {q: sorted({a + b - q for a, b in couplers if q in (a, b)}) for q in range(n)}
    paths = [(u, v, w) for v in range(n) for u, w in itertools.combinations(near[v], 2)]
    e = len(couplers)
    counts = dict(delta=n, chi=e, T1=n, Tp=n, J=e, G=e, xi=e, kappa=len(paths))
    ends = np.cumsum([0, *counts.values()])
    at = {t: slice(int(a), int(b)) for t, a, b in zip(counts, ends, ends[1:])}
    n_std = 3 * n + e
    return SimpleNamespace(
        name=name, n=n, couplers=couplers, measure=measure, paths=paths, counts=counts, at=at,
        crosstalk=[(a, b) if a in measure else (b, a) for a, b in couplers],                    # (measure qubit, data qubit)
        n_par=int(ends[-1]), n_std=n_std, n_hidden=int(ends[-1]) - n_std,                       # parameters: all, standard, hidden
        hidden_at={t: slice(at[t].start - n_std, at[t].stop - n_std) for t in HIDDEN}           # place in a row of hidden effects only
    )


SEGMENTS = {"line": make_segment("line", 3, [(0, 1), (1, 2)], (1,)),
            "plaquette": make_segment("plaquette", 4, [(0, 1), (1, 2), (2, 3), (3, 0)], (0, 2)),
            "star": make_segment("star", 5, [(0, 1), (0, 2), (0, 3), (0, 4)], (0,))}


def rounds_of(dev, groups, shapes=None):
    """Splits groups of qubits into as few rounds as possible: [[numbers of the groups in this round], ...]. Groups that
    share a qubit or a coupler cannot run together. shapes: the shape of every group. If given, every round gets a
    proportional share of every shape."""
    # graph of the conflicts; its colours are the rounds. Try three ways to colour it and keep the one with the fewest rounds.
    near = [set(g) | {j for q in g for j in dev.neighbours[q]} for g in groups]
    conflict = nx.Graph()
    conflict.add_nodes_from(range(len(groups)))
    pairs = itertools.combinations(range(len(groups)), 2)
    conflict.add_edges_from((i, j) for i, j in pairs if near[i] & set(groups[j]))
    attempts = [nx.greedy_color(conflict, strategy) for strategy in ("largest_first", "smallest_last", "DSATUR")]
    round_of = min(attempts, key=lambda colours: max(colours.values()))

    # move segments between rounds until every round has a proportional share of every shape; the number of rounds stays
    if shapes is not None:
        rng, kinds, n_rounds = np.random.default_rng(0), sorted(set(shapes)), max(round_of.values()) + 1
        count = np.zeros((n_rounds, len(kinds)))                                    # segments per round and shape
        for i, shape in enumerate(shapes): count[round_of[i], kinds.index(shape)] += 1
        wanted = count.mean(0)
        uneven = lambda row: ((row - wanted) ** 2).sum()

        for step in range(steps := 20_000):
            first, new = int(rng.integers(len(shapes))), int(rng.integers(n_rounds))
            old = round_of[first]
            if new == old: continue
            # all segments of the two rounds that are connected by conflicts change places together, so no new conflict arises
            patch, todo = {first}, [first]
            while todo:
                more = {j for j in conflict[todo.pop()] if round_of[j] in (old, new)} - patch
                patch |= more
                todo += more
            change = np.zeros(len(kinds))
            for j in patch: change[kinds.index(shapes[j])] += 1 if round_of[j] == old else -1

            before = uneven(count[new]) + uneven(count[old])
            worse = uneven(count[new] + change) + uneven(count[old] - change) - before
            tolerance = 0.5 * (1 - step / steps) + 0.02                             # early on, small steps back are allowed
            if worse <= 0 or rng.random() < np.exp(-worse / tolerance):
                count[new] += change
                count[old] -= change
                for j in patch: round_of[j] = new if round_of[j] == old else old

    return [[i for i in sorted(round_of) if round_of[i] == r] for r in range(max(round_of.values()) + 1)]


def cover(dev, shapes):
    """Segments [(shape, qubits)] that together contain every coupler. Lines fill what the larger shapes miss.
    Together with stars every square is used, otherwise every other one."""
    measure, found = np.flatnonzero(dev.is_measure).tolist(), []
    if "star" in shapes:
        found += [("star", (m, *dev.neighbours[m])) for m in measure if len(dev.neighbours[m]) == 4]
    if "plaquette" in shapes:
        halves = [], []
        for m in measure:
            x, y = dev.xy[m]
            q = tuple(dev.at.get((x + dx, y + dy)) for dx, dy in ((0, 0), (1, 1), (2, 0), (1, -1)))
            if None not in q and all((q[a], q[b]) in dev.coupler for a, b in SEGMENTS["plaquette"].couplers):
                halves[(x // 2 + y // 2) % 2].append(("plaquette", q))
        found += halves[0] + halves[1] if len(shapes) > 1 else max(halves, key=len)
    # lines for all couplers that are still missing
    used = {frozenset((q[a], q[b])) for name, q in found for a, b in SEGMENTS[name].couplers}
    for m in measure:
        left, (x, y) = [q for q in dev.neighbours[m] if frozenset((m, q)) not in used], dev.xy[m]
        for dx, dy in ((1, 1), (1, -1)):                                        # opposite neighbours first
            a, b = dev.at.get((x - dx, y - dy)), dev.at.get((x + dx, y + dy))
            if a in left and b in left:
                found.append(("line", (a, m, b)))
                left.remove(a)
                left.remove(b)
        while len(left) >= 2: found.append(("line", (left.pop(0), m, left.pop(0))))
        if left and len(dev.neighbours[m]) > 1:
            found.append(("line", (left[0], m, next(q for q in dev.neighbours[m] if q != left[0]))))
    return found

"""Technical part, not specific to our method: the exact solution for a few qubits, the Hahn echo of our own measurement, and
what a lab does today: T1 decay, echo (T2), Ramsey (frequency) and conditional Ramsey (ZZ). The standard calibration does not
look for hidden effects."""
from collections import defaultdict
from functools import lru_cache, reduce
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.optimize import least_squares

from .chip import Chip, N_GATES, SEGMENTS, TIMES, UNIT, rounds_of

DELAYS = dict(T1=np.geomspace(4, 1600, 13), echo=np.geomspace(4, 1000, 13), ramsey=np.linspace(0, 300, 200),
              conditional=np.linspace(0, 100, 100))
PAULI = {name: sp.csr_matrix(np.array(m, complex)) for name, m in dict(
    X=[[0, 1], [1, 0]], Y=[[0, -1j], [1j, 0]], Z=[[1, 0], [0, -1]], lower=[[0, 1], [0, 0]], higher=[[0, 0], [1, 0]]).items()}
KET = {"0": np.array([1, 0], complex), "1": np.array([0, 1], complex), "+": np.array([1, 1]) / np.sqrt(2)}


# ---------------------------------------------------------------- equation of motion
@lru_cache(maxsize=None)
def term(n, kind, name, qubits):
    """One term of the equation of motion, as a matrix acting on the flattened density matrix.
    coherent: -i [A, rho].   dissipator: A rho A† - (A†A rho + rho A†A) / 2."""
    # A: the operator `name` on each qubit in `qubits`, identity on the others
    A = reduce(lambda a, b: sp.kron(a, b, "csr"), [PAULI[name] if q in qubits else sp.identity(2, format="csr") for q in range(n)])
    I = sp.identity(2 ** n, format="csr")
    if kind == "coherent": return (-1j * (sp.kron(A, I) - sp.kron(I, A.T))).tocsr()
    AA = A.conj().T @ A
    return (sp.kron(A, A.conj()) - 0.5 * sp.kron(AA, I) - 0.5 * sp.kron(I, AA.T)).tocsr()


def chip_lindbladian(dev, chip, qubits):
    """All terms of the chip that touch `qubits`. Every other qubit sits in |0>. H = pi f Z..Z + pi J (XX + YY)."""
    n, position = len(qubits), {q: i for i, q in enumerate(qubits)}
    inside = lambda group: tuple(sorted(position[q] for q in group if q in position))
    # z {qubits: frequency}, dephasing {qubits: rate}. A coupler to a qubit outside acts on the inner qubit alone.
    z, dephasing, L = defaultdict(float), defaultdict(float), sp.csr_matrix((4 ** n, 4 ** n), dtype=complex)
    for q, i in position.items(): z[(i,)] += chip.delta[q]
    for k, pair in enumerate(dev.couplers):
        if members := inside(pair):
            z[members] += chip.chi[k] / 2
            dephasing[members] += chip.G[k]
            if len(members) == 2 and chip.J[k]:
                L = L + np.pi * chip.J[k] * (term(n, "coherent", "X", members) + term(n, "coherent", "Y", members))
    for path, value in chip.kappa.items():
        if inside(path): z[inside(path)] += value / 2
    for members, f in z.items():
        if f: L = L + np.pi * f * term(n, "coherent", "Z", members)
    for members, rate in dephasing.items():
        if rate: L = L + rate * term(n, "dissipator", "Z", members)
    for q, i in position.items():
        # up: share of excitation in the total rate 1/T1
        pure, up = max(1 / chip.T2[q] - 0.5 / chip.T1[q], 0), chip.heat[q]
        L = (L + up / chip.T1[q] * term(n, "dissipator", "higher", (i,))
             + (1 - up) / chip.T1[q] * term(n, "dissipator", "lower", (i,)) + pure / 2 * term(n, "dissipator", "Z", (i,)))
    return L.tocsr()


def exact_line(p, settings):
    """Exact probabilities (settings, times, outcomes) of one line of three qubits, to test the fast simulator.
    p {type: values} in µs and MHz, settings [(initial state, driven qubits, basis, share)]."""
    line = SEGMENTS["line"]
    chip = Chip(p["T1"], 1 / (0.5 / p["T1"] + 1 / p["Tp"]), p["delta"], p["chi"], p["J"], p["G"], {}, {line.paths[0]: p["kappa"][0]}, heat=np.zeros(3))
    # evolution of the density matrix during one unit of 2.5 µs
    wait = expm(chip_lindbladian(SimpleNamespace(couplers=line.couplers), chip, [0, 1, 2]).toarray() * UNIT)
    on_all = lambda gates: np.kron(np.kron(gates[0], gates[1]), gates[2])
    turn = lambda angle: np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * np.array([[0, 1], [1, 0]])
    H, S = np.array([[1, 1], [1, -1]]) / np.sqrt(2), np.diag([1, -1j])
    before_readout = {"Z": np.eye(2), "X": H, "Y": H @ S}                       # turns the wanted direction into Z
    out = np.zeros((len(settings), len(TIMES), 8))
    for s, (state, driven, basis, _) in enumerate(settings):
        angles = np.zeros(3)                                                    # rotation of every qubit by one pulse
        for m in driven:
            angles[m] += np.pi
            for e, (source, target) in enumerate(line.crosstalk):
                if source == m: angles[target] += np.pi * p["xi"][e]
        pulse, rotate = on_all([turn(a) for a in angles]), on_all([before_readout[b] for b in basis])
        ket = on_all([KET[c] for c in state])
        rho = np.outer(ket, ket.conj()).ravel()
        for unit in range(1, round(max(TIMES) / UNIT) + 1):
            rho = wait @ rho
            if unit * UNIT in TIMES:
                out[s, list(TIMES).index(unit * UNIT)] = np.diag(rotate @ rho.reshape(8, 8) @ rotate.conj().T).real
            if unit <= N_GATES: rho = (pulse @ rho.reshape(8, 8) @ pulse.conj().T).ravel()
    return out


# ---------------------------------------------------------------- noise-free curves
def curve(dev, chip, qubits, state, read, delays, echo=False):
    """Average of the first qubit after each delay, all qubits starting in `state`. read: X, Z, or XY for x + iy.
    echo: an X gate on the first qubit halfway."""
    n = len(qubits)
    ket = reduce(np.kron, [KET[c] for c in state])
    # start: flattened density matrix. row: its product with a density matrix is the average of the operator we read
    on_first = lambda name: np.kron(PAULI[name].toarray(), np.eye(2 ** (n - 1)))     # operator on the first qubit
    start, row = np.outer(ket, ket.conj()).ravel(), 0
    for factor, name in zip((1, 1j), read): row = row + factor * on_first(name).T.ravel()
    flip = np.kron(on_first("X"), on_first("X"))                                                 # the echo pulse, acting on the density matrix
    L = chip_lindbladian(dev, chip, qubits).toarray()
    U, values = np.eye(L.shape[0], dtype=complex), []
    steps = np.round(np.diff(delays, prepend=0) / (2 if echo else 1), 9)
    propagator = {t: expm(L * t) for t in set(steps)}
    for t in steps:                                                             # U: evolution up to this delay (echo: up to half of it)
        U = propagator[t] @ U
        values.append(row @ (U @ (flip @ (U @ start))) if echo else row @ (U @ start))
    return np.array(values) if len(read) == 2 else np.array(values).real


def exact_curves(job):
    """{experiment: curve} of one qubit, averaged over the time blocks. job: (dev, time blocks of the true chip, qubit), as one
    argument so that several processor cores can share the qubits. The key of a conditional Ramsey is the excited
    neighbour. The two strongest exchange partners are simulated with the qubit."""
    dev, blocks, q = job
    # neighbours that swap excitations with q, the strongest first
    J = {j: blocks[0].J[dev.coupler[q, j]] for j in dev.neighbours[q]}
    partners = sorted((j for j in J if J[j] > 0), key=lambda j: -J[j])
    group, out = [q] + partners[:2], defaultdict(list)
    rest = "0" * (len(group) - 1)
    for b in blocks:
        out["echo"].append(curve(dev, b, group, "+" + rest, "X", DELAYS["echo"], echo=True))
        out["T1"].append(curve(dev, b, group, "1" + rest, "Z", DELAYS["T1"]))
        out["ramsey"].append(curve(dev, b, group, "+" + rest, "XY", DELAYS["ramsey"]))
        for j in dev.neighbours[q]:
            others = [k for k in partners if k != j][:2]
            out[j].append(curve(dev, b, [q, j] + others, "+1" + "0" * len(others), "XY", DELAYS["conditional"]))
    return {k: np.mean(v, 0) for k, v in out.items()}


def with_noise(y, readout_error, shots, rng):
    """Adds shot noise and readout errors; the readout errors are undone on average."""
    if np.iscomplexobj(y):
        return with_noise(y.real, readout_error, shots, rng) + 1j * with_noise(y.imag, readout_error, shots, rng)
    e, p = readout_error, np.clip((1 + y) / 2, 0, 1)
    return (2 * rng.binomial(shots, (1 - e) * p + e * (1 - p)) / shots - 1) / (1 - 2 * e)


# ---------------------------------------------------------------- fits
def decay_guess(t, y, smallest=0.05, enough=3, points=40, otherwise=300.0):
    """Logarithm of the decay time, from a straight line through the logarithm of the signal"""
    good = y > smallest
    if good.sum() < enough: return np.log(otherwise)
    slope = np.polyfit(t[good][:points], np.log(y[good][:points]), 1)[0]
    return np.log(np.clip(-1 / slope if slope < 0 else 300, 2, 1e4))


def fit_echo(t, y, shots, readout_error):
    """(1 / T2, variance) from an echo a * exp(-t / T2). Every point counts with its shot noise."""
    noise = np.sqrt(np.clip(1 - ((1 - 2 * readout_error) * y) ** 2, 0.02, 1) / shots) / (1 - 2 * readout_error)
    error = lambda p: (p[0] * np.exp(-t * np.exp(p[1])) - y) / noise            # p[1]: logarithm of the rate
    result = least_squares(error, [1, -decay_guess(t, y)], bounds=([0.5, -9.9], [1.5, 1]))
    rate = np.exp(result.x[1])
    return rate, rate ** 2 * np.linalg.inv(result.jac.T @ result.jac)[1, 1]


def fit_frequency(t, z):
    """Frequency (MHz) of a decaying oscillation z = x + iy. The Fourier peak gives the starting value."""
    def error(p):
        d = p[0] * np.exp(-t / np.exp(p[1]) + 1j * (2 * np.pi * p[2] * t + p[3])) - z
        return np.concatenate([d.real, d.imag])
    peak = np.fft.fftfreq(8192, t[1] - t[0])[np.argmax(np.abs(np.fft.fft(z, 8192)))]
    start = [1, decay_guess(t, np.abs(z), 0.1, 6, 60, 100.0), peak, 0]
    return least_squares(error, start, bounds=([0.5, 0, -0.5, -np.pi], [1.5, 9.9, 0.5, np.pi])).x[2]


# ---------------------------------------------------------------- the two calibrations
def measure_echo(dev, truth, curves, seconds):
    """(1 / T2, variance) of every qubit from a Hahn echo with the given QPU time. Slow frequency drift looks like dephasing
    in the segments; an echo cancels it. 2 rounds: first the measure qubits, then the data qubits, neighbours in |0>.
    curves: `exact_curves` of every qubit."""
    rng, t = np.random.default_rng([truth.seed, 1]), DELAYS["echo"]
    shots = max(1, round(seconds / 2 / (np.sum(t + dev.shot_time) * 1e-6)))
    fits = [fit_echo(t, with_noise(y["echo"], e, shots, rng), shots, e) for y, e in zip(curves, dev.readout)]
    return tuple(np.array(fits).T)


def standard_calibration(dev, truth, curves, seconds):
    """Map of the chip from standard measurements with the given QPU time. curves: `exact_curves` of every qubit."""
    rng = np.random.default_rng(truth.seed)
    duration = {name: np.sum(t + dev.shot_time) * 1e-6 for name, t in DELAYS.items()}
    third = seconds / 3                                                         # decays, Ramsey and conditional Ramsey get a third each
    shots = dict(
        decay=third / 2 / (duration["T1"] + duration["echo"]),
        ramsey=third / 2 / (2 * duration["ramsey"]),                            # 2 rounds: chessboard colours
        conditional=third / (len(rounds_of(dev, dev.couplers)) * 4 * duration["conditional"]))      # both directions, X and Y
    shots = {k: max(1, round(v)) for k, v in shots.items()}

    # one noisy curve of qubit q
    noisy = lambda name, q, kind: with_noise(curves[q][name], dev.readout[q], shots[kind], rng)
    qubits, t = range(dev.n), DELAYS
    T1 = np.empty(dev.n)
    for q in qubits:                                                            # fit a * exp(-t / T1) + b to the population of |1>
        y = (1 - noisy("T1", q, "decay")) / 2
        error = lambda p: p[0] * np.exp(-t["T1"] / np.exp(p[1])) + p[2] - y
        T1[q] = np.exp(least_squares(error, [1, decay_guess(t["T1"], y), 0], bounds=([0.5, 0, -0.2], [1.5, 9.9, 0.2])).x[1])
    T2 = np.array([1 / fit_echo(t["echo"], noisy("echo", q, "decay"), shots["decay"], dev.readout[q])[0] for q in qubits])
    f = np.array([fit_frequency(t["ramsey"], noisy("ramsey", q, "ramsey")) for q in qubits])
    # how much the frequency of q changes when j is excited
    shift = lambda q, j: f[q] - fit_frequency(t["conditional"], noisy(j, q, "conditional"))
    chi = np.array([max((shift(a, b) + shift(b, a)) / 2, 1e-6) for a, b in dev.couplers])
    # Ramsey sees the frequency shifted by the ZZ of all neighbours in |0>; take that out
    neighbours_zz = np.array([chi[[dev.coupler[q, j] for j in dev.neighbours[q]]].sum() / 2 for q in qubits])
    nothing = np.zeros(len(dev.couplers))                                       # hidden effects are not measured
    return Chip(T1, np.minimum(T2, 2 * T1), f - neighbours_zz, chi, nothing, nothing.copy())

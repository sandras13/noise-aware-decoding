"""The surface code on the chip (where it fits, its circuit with the noise that follows from the Lindblad parameters) and the
decoders."""
import ctypes
import itertools
import os
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymatching
import stim

# The same function builds the real circuit (from the true chip) and the decoder's expectation (from a map).
MEASUREMENTS = {"M", "MX", "MR", "MRX"}


@lru_cache(maxsize=None)
def ideal_memory(d, basis):
    """Noise-free circuit, its instructions, and the qubit pairs that share a gate."""
    circuit = stim.Circuit.generated(f"surface_code:rotated_memory_{basis}", distance=d, rounds=d).flattened()
    acts = {"CX", "H", "R", "RX"} | MEASUREMENTS
    steps = [(i.name, [t.value for t in i.targets_copy()] if i.name in acts else [], str(i)) for i in circuit]
    return circuit, steps, sorted({(min(p), max(p)) for name, t, _ in steps if name == "CX" for p in zip(t[::2], t[1::2])})


def all_places(dev, d):
    """Every position of the distance-d code on the chip. mirror swaps the two boundary types."""
    circuit, _, pairs = ideal_memory(d, "z")
    spots, shifts, places = circuit.get_final_qubit_coordinates(), range(-2, 2 * dev.n // 10, 2), []
    for mirror, sy, sx in itertools.product((False, True), shifts, shifts):
        try:                                                                    # where: {qubit number in the circuit: qubit on the chip}
            where = {q: dev.at[(int(y if mirror else x) + sx, int(x if mirror else y) + sy)] for q, (x, y) in spots.items()}
            coupler = {(a, b): dev.coupler[where[a], where[b]] for a, b in pairs}
        except KeyError: continue                                               # off the chip, or a dead coupler
        ids = sorted(where)
        places.append(SimpleNamespace(d=d, ids=ids, qubits=[where[i] for i in ids], id_of={where[i]: i for i in ids}, coupler=coupler))
    return places


def memory_circuit(dev, place, chip, basis):
    """The code runs for d rounds with the noise of `chip`."""
    q, ids, id_of, lines = place.qubits, place.ids, place.id_of, []
    T1, T2 = chip.T1[q], np.minimum(chip.T2[q], 2 * chip.T1[q])
    # exchange and correlated dephasing with qubits outside the code act on the inner qubit alone
    outside = [[dev.coupler[a, b] for b in dev.neighbours[a] if b not in id_of] for a in q]
    J_out, G_out = (np.array([v[k].sum() for k in outside]) for v in (chip.J, chip.G))
    # hidden effects that lie inside the code, with the qubit numbers of the circuit
    zzz = [([id_of[a] for a in path], v) for path, v in chip.kappa.items() if all(a in id_of for a in path)]
    crosstalk = [(id_of[m], id_of[a], v) for (m, a), v in chip.xi.items() if m in id_of and a in id_of]
    readout = dict(zip(ids, dev.readout[q]))
    turn = lambda f, t: np.sin(np.pi * f * t) ** 2                              # error probability of a coherent term

    def correlated(pauli, qubits, p):
        if p > 1e-7: lines.append(f"CORRELATED_ERROR({min(p, 0.5):.10g}) " + " ".join(f"{pauli}{i}" for i in qubits))

    # go through the ideal circuit and add the errors
    names, measured, rotated = set(), set(), set()                              # of the current layer
    for name, targets, text in ideal_memory(place.d, basis)[1]:
        if name == "TICK":                                                      # the layer is complete: add its noise
            # duration of the layer, set by its slowest operation
            t = (dev.t_measure if names & MEASUREMENTS else dev.t_2q if "CX" in names
                 else dev.t_1q if "H" in names and not names & {"R", "RX"} else 0)
            if t:
                # errors of single qubits: relaxation (X and Y), dephasing (Z)
                flip = (1 - np.exp(-t / T1)) / 4
                px = flip + turn(J_out, t)
                pz = np.clip((1 - np.exp(-t / T2)) / 2 - flip, 0, None) + (1 - np.exp(-2 * G_out * t)) / 2
                for i, x, z in zip(ids, np.minimum(px, 0.3), np.minimum(pz, 0.39)):
                    if i not in measured: lines.append(f"PAULI_CHANNEL_1({x:.10g},{x:.10g},{z:.10g}) {i}")
                # errors of pairs and triples: ZZ, exchange, correlated dephasing, ZZZ, crosstalk
                for pair, k in place.coupler.items():
                    correlated("Z", pair, turn(chip.chi[k] / 2, t))
                    for pauli in "XY": correlated(pauli, pair, turn(chip.J[k], t))
                    correlated("Z", pair, (1 - np.exp(-2 * chip.G[k] * t)) / 2)
                for triple, v in zzz: correlated("Z", triple, turn(v / 2, t))
                for m, a, v in crosstalk:
                    if m in rotated and v > 0: lines.append(f"X_ERROR({np.sin(np.pi * v / 4) ** 2:.10g}) {a}")
            names, measured, rotated = set(), set(), set()
        if name in MEASUREMENTS:
            lines += [f"{'Z' if 'X' in name else 'X'}_ERROR({readout[i]:.10g}) {i}" for i in targets]
            measured |= set(targets)
        if name == "H": rotated |= set(targets)
        lines.append(text)
        names.add(name)
        if name == "CX":
            lines += [f"DEPOLARIZE2({dev.cz[place.coupler[min(p), max(p)]]:.10g}) {p[0]} {p[1]}" for p in zip(targets[::2], targets[1::2])]
    return stim.Circuit("\n".join(lines))


# ================================================================ decoders
# A decoder gets the syndrome (which checks changed) and its list of possible errors. It answers: was the logical qubit
# flipped?
#
# matching              finds the likeliest set of errors on a graph
# correlated matching   runs matching twice, the first answer changes the weights of the second
# tensor network        adds up all errors that fit the syndrome, for "flipped" and "not flipped" (inner loop in tn_decoder.cpp)
DECODERS = ["matching", "correlated matching", "tensor network"]
# settings of `tensor_network` that give the true probability up to about 0.3 % (relative), about 15 times slower
EXACT = dict(effort=(1e-7,), most_entries=20_000)


def build_decoder(name, circuit):
    """A function: syndromes -> was the logical qubit flipped?"""
    if name == "tensor network":
        probability = tensor_network(circuit)
        return lambda syndromes: probability(syndromes) > 0.5

    # matching needs a graph: every error is split into parts that flip at most two checks. Some correlated errors leave a
    # part that flips no check; matching cannot use it, so it is dropped.
    correlated, model = name == "correlated matching", stim.DetectorErrorModel()
    for item in circuit.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True,
                                             approximate_disjoint_errors=True).flattened():
        if item.type != "error":
            model.append(item)
            continue
        groups = itertools.groupby(item.targets_copy(), key=lambda t: t.is_separator())
        parts = [part for separator, part in ((s, list(g)) for s, g in groups)
                 if not separator and any(t.is_relative_detector_id() for t in part)]
        if parts: model.append("error", item.args_copy(), [t for part in parts for t in (stim.target_separator(), *part)][1:])
    graph = pymatching.Matching.from_detector_error_model(model, enable_correlations=correlated)
    return lambda syndromes: graph.decode_batch(syndromes, enable_correlations=correlated)[:, 0].astype(bool)


# ---------------------------------------------------------------- tensor network
def contraction_plan(circuit):
    """The order of the contraction as flat arrays, see `Plan` in tn_decoder.cpp, and the factor that belongs to errors which
    flip the logical qubit without any trace."""
    errors = defaultdict(float)                                             # {(checks it touches, flips the logical qubit?): probability}
    for item in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
        if item.type != "error": continue
        targets, p = item.targets_copy(), item.args_copy()[0]
        effect = (tuple(sorted(t.val for t in targets if t.is_relative_detector_id())), any(t.is_logical_observable_id() for t in targets))
        errors[effect] = errors[effect] * (1 - p) + p * (1 - errors[effect])                # errors with the same effect are merged
    unseen = np.prod([1 - 2 * p for (touched, _), p in errors.items() if not touched])

    place = circuit.get_detector_coordinates()                              # (x, y, time)
    order = sorted(range(circuit.num_detectors), key=lambda c: (place[c][2], place[c][0], place[c][1]))
    rank = {c: i for i, c in enumerate(order)}
    todo = defaultdict(list)                                                # every error is treated at the first check that it touches
    for (touched, flips), p in errors.items():
        if touched and p > 0: todo[min(touched, key=rank.get)].append((touched, flips, p))

    # walk through the checks. A check is open from its first error until all its errors are done; it then frees its bit.
    slot, empty = {}, list(range(62, -1, -1))                               # bit of the table that an open check uses; free bits
    close, opened, live, treated, links = [], [], [], [], []                # one entry per check
    for c in order:
        todo[c].sort(key=lambda error: -error[2])
        needed = dict.fromkeys([t for touched, *_ in todo[c] for t in touched] + [c])
        new = [t for t in needed if t not in slot]
        for t in new: slot[t] = empty.pop()
        opened.append([(t, slot[t]) for t in new])
        live.append(list(slot.items()))
        close.append(slot[c])
        treated.append([(sum(1 << slot[t] for t in touched) | (flips << 63), p) for touched, flips, p in todo[c]])
        links += [[(t, slot[t]) for t in touched] for touched, *_ in todo[c]]
        empty.append(slot.pop(c))

    # lists of different lengths become one long array plus the places where each list starts
    integers = lambda x: np.array(x, np.int32)
    starts = lambda lists: integers(np.r_[0, np.cumsum([len(l) for l in lists])])
    columns = lambda lists: [integers(x) for x in zip(*(pair for l in lists for pair in l))]
    flip, p = zip(*(e for l in treated for e in l))
    return [integers(close), starts(opened), *columns(opened), starts(treated), starts(live), *columns(live),
            np.array(flip, np.uint64), np.array(p), starts(links), *columns(links)], unseen


def tensor_network(circuit, effort=(1e-4, 1e-5), unclear=1e-2, most_entries=1000):
    """Returns a function: syndromes -> probability that the logical qubit was flipped.
    It goes through the checks one by one and keeps a table over the open checks. Each error mixes the table with a flipped
    copy of itself; when all errors of a check are done, its measured value is inserted. The table keeps only entries that
    still matter.
    effort: entries below this fraction of the best one are ignored. A syndrome moves on to the next, finer value only while
    its answer is unclear. (5e-4, 1e-5) is faster, with about 0.4 % more logical errors at distance 5.
    The default is made for the yes/no decision; small probabilities come out too small. For exact ones use **EXACT."""
    # compile tn_decoder.cpp when needed (macOS needs Apple's command line tools)
    source = Path(__file__).with_name("tn_decoder.cpp")
    library = source.with_suffix(".dylib")
    if not library.exists() or library.stat().st_mtime < source.stat().st_mtime:
        fresh = library.with_name(f"tn_decoder_{os.getpid()}.dylib")
        subprocess.run(["clang++", "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(fresh)], check=True)
        os.replace(fresh, library)
    decode = ctypes.CDLL(str(library)).decode

    plan, unseen = contraction_plan(circuit)
    effort, clear = np.array(effort, float), np.full(len(effort), unclear)
    clear[-1] = 1
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)

    def flip_probability(syndromes):
        y, out = np.ascontiguousarray(syndromes, np.uint8), np.empty(len(syndromes))
        decode(len(plan[0]), len(plan[9]), *map(pointer, plan), ctypes.c_double(0.03), int(most_entries),
               len(effort), pointer(effort), pointer(clear), len(y), pointer(y), pointer(out))
        return np.nan_to_num(0.5 - (0.5 - out) * unseen, nan=0.5)
    return flip_probability


# ---------------------------------------------------------------- jobs for several processor cores, so each takes one argument
def logical_error_rates(job):
    """{(map, decoder): logical error rate}. The syndromes come from the true chip, the decoders only know their map. Each
    syndrome counts with the true probability that the decoder's answer is wrong, which is less noisy than counting."""
    dev, truth, maps, place, shots, seed = job
    rates = defaultdict(float)
    for basis in "zx":
        real = memory_circuit(dev, place, truth, basis)
        syndromes, _ = real.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        # many syndromes repeat, so each different one is decoded once
        packed, count = np.unique(np.packbits(syndromes, axis=1), axis=0, return_counts=True)
        s = np.unpackbits(packed, axis=1, count=syndromes.shape[1]).astype(bool)
        p = tensor_network(real, **EXACT)(s)                                    # true probability of a flip
        for name, m in maps.items():
            circuit = memory_circuit(dev, place, m, basis)
            for decoder in DECODERS:
                best_possible = m is truth and decoder == "tensor network"      # already known from p
                flips = p > 0.5 if best_possible else build_decoder(decoder, circuit)(s)
                rates[name, decoder] += (count * np.where(flips, 1 - p, p)).sum() / shots / 2
    return dict(rates)


def predicted_rate(job):
    """Logical error rate of one place, simulated with the noise of a map (correlated matching)"""
    dev, m, place, shots, seed = job
    wrong = 0
    for basis in "zx":
        circuit = memory_circuit(dev, place, m, basis)
        syndromes, flips = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        wrong += (build_decoder("correlated matching", circuit)(syndromes) != flips[:, 0]).mean() / 2
    return wrong

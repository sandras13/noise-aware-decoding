"""The large or technical building blocks behind main.ipynb. The steps of the method are in the notebook itself.

chip          published values, all noise parameters of a chip (Chip), the segments that cover it, shared numbers (cfg)
simulator     fast simulator for segments (Simulator, runs on the graphics chip), and the simulated measurements
calibration   exact solution for a few qubits; the Hahn echo; the standard calibration of a lab for comparison
networks      the two networks of the estimator (FirstGuess, Correction), and random segments to train them
surface_code  the code on the chip as a noisy circuit, and its decoders
"""

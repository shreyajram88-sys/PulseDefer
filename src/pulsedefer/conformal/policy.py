"""Decide which beats are automated. Everything else goes to a human.

`decide` is the policy PulseDefer uses. It beat class-conditional conformal sets on the
30 calibration patients (reports/deferral.json); `automated` keeps that rival available.
"""

import numpy as np

RUN = 8  # beats
# Lowest limit that deferred at most 5% more training beats.
FAST_BPM = 120.0
# Defers 20% of calibration beats, counting the fast-rhythm rule and the signal-quality gate.
MIN_CONFIDENCE = 0.99167
NORMAL = 0


def sustained_fast(rr: np.ndarray, patient: np.ndarray, bpm: float = FAST_BPM) -> np.ndarray:
    """True where the median of the last 8 RR intervals (seconds) is faster than bpm."""
    out = np.zeros(len(rr), dtype=bool)
    for p in np.unique(patient):
        own = np.flatnonzero(patient == p)
        if len(own) >= RUN:
            last = np.lib.stride_tricks.sliding_window_view(rr[own], RUN)
            out[own[RUN - 1 :]] = np.median(last, axis=1) < 60 / bpm
    return out


def decide(prob: np.ndarray, fast: np.ndarray, readable: np.ndarray) -> np.ndarray:
    """True where a beat is automated: readable signal, a confident call, no fast "normal"."""
    confident = prob.max(axis=1) >= MIN_CONFIDENCE
    return readable & confident & ~(fast & (prob.argmax(axis=1) == NORMAL))


def automated(prob: np.ndarray, sets: np.ndarray, fast: np.ndarray | None = None) -> np.ndarray:
    """Conformal rival to `decide`: automate only if the set holds exactly the network's top class.

    Thresholds differ by class, so a set can hold one class that is not the top one.
    A fast rhythm is never automatically called normal, because relative timing cannot
    tell a long supraventricular run from the patient's own rhythm.
    """
    top = prob.argmax(axis=1)
    auto = (sets.sum(axis=1) == 1) & sets[np.arange(len(sets)), top]
    if fast is not None:
        auto &= ~(fast & (top == NORMAL))
    return auto

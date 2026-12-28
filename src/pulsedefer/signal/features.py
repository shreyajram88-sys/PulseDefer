"""Timing features that use past beats only."""

from collections import deque

import numpy as np

from .filters import FS

RR_FEATURES = ("rr", "rr_ratio", "rr_previous_ratio", "rr_resting_ratio")


class TypicalBeat:
    """Median shape of the patient's last 40 beats, using past beats only.

    A ventricular beat differs from it; a supraventricular beat mostly does not. The
    median ignores occasional odd beats, but follows them if they become the majority.
    """

    def __init__(self, history: int = 40):
        self._past: deque[np.ndarray] = deque(maxlen=history)

    def push(self, window: np.ndarray) -> np.ndarray:
        """Return the typical beat before this one, then remember this one."""
        typical = np.median(self._past, axis=0) if self._past else window
        self._past.append(window)
        return typical.astype(np.float32)


class RRFeatures:
    """Compare each RR interval with recent beats and with the patient's slower rhythm.

    The 10-beat median adapts to a sustained fast run within seconds, which makes the
    run look normal. The upper quartile of 100 beats keeps a memory of resting rhythm.
    """

    def __init__(self, recent: int = 10, resting: int = 100):
        self._past: deque[float] = deque(maxlen=recent)
        self._long: deque[float] = deque(maxlen=resting)
        self._last_r: int | None = None

    def push(self, r: int) -> np.ndarray | None:
        """Features for a beat at sample r, or None for the first beat."""
        previous, self._last_r = self._last_r, r
        if previous is None:
            return None
        rr = (r - previous) / FS
        typical = float(np.median(self._past)) if self._past else rr
        before = self._past[-1] if self._past else rr
        resting = float(np.quantile(self._long, 0.75)) if self._long else rr
        self._past.append(rr)
        self._long.append(rr)
        return np.array([rr, rr / typical, rr / before, rr / resting], dtype=np.float32)

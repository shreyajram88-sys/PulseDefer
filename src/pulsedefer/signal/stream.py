"""The only path from raw ECG to model input, used for both training and serving."""

from collections import deque
from typing import NamedTuple

import numpy as np

from .features import RRFeatures, TypicalBeat
from .filters import Bandpass, RunningScale
from .quality import SignalQuality
from .rpeak import Peak, RPeakDetector

BEFORE = 126
AFTER = 180
WINDOW = BEFORE + AFTER


class Beat(NamedTuple):
    r: int  # sample index of the R peak
    ready_at: int  # samples needed before this beat could be produced
    window: np.ndarray  # (306,) float32, R peak at index 126
    typical: np.ndarray  # (306,) float32, median shape of the last 40 beats
    rr: np.ndarray  # (4,) float32, see features.RR_FEATURES
    readable: bool  # False if the signal around this beat was too noisy to trust


class BeatStream:
    """Turn raw 360 Hz single-lead ECG chunks into model-ready beats.

    The first beat only starts the RR clock and is not returned.
    """

    KEEP = 20 * 360  # covers beats recovered late by the detector's search-back

    def __init__(self) -> None:
        self._bandpass = Bandpass(0.5, 40)
        self._scale = RunningScale()
        self._detector = RPeakDetector()
        self.quality = SignalQuality()
        self._rr = RRFeatures()
        self._typical = TypicalBeat()
        self._x = np.empty(0)
        self._s = np.empty(0)
        self._start = 0
        self._waiting: deque[Peak] = deque()

    def readable_at(self, r: int) -> bool:
        """Whether a beat at sample r, found or missed, falls in readable signal.

        This is the latest verdict when the beat's window ends, so it adds no delay.
        """
        return self.quality.readable_at(r + AFTER)

    def push(self, chunk: np.ndarray) -> list[Beat]:
        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim != 1:
            raise ValueError("expected a 1D chunk of samples")
        if not np.isfinite(chunk).all():
            raise ValueError("chunk contains NaN or infinite samples")
        if len(chunk) == 0:
            return []
        x = self._bandpass(chunk)
        self._x = np.concatenate([self._x, x])
        self._s = np.concatenate([self._s, self._scale(x)])
        self._waiting.extend(self._detector.push(x))
        self.quality.push(x)

        beats = []
        end = self._start + len(self._x)
        while self._waiting and self._waiting[0].r + AFTER <= end:
            peak = self._waiting.popleft()
            rr = self._rr.push(peak.r)
            ready_at = max(peak.r + AFTER, peak.known_at)
            first = peak.r - BEFORE
            # The KEEP test makes very late beats drop the same way for any chunk size.
            if rr is None or first < 0 or ready_at - first > self.KEEP:
                continue
            lo = first - self._start
            scale = max(self._s[lo + WINDOW - 1], 1e-6)
            window = (self._x[lo : lo + WINDOW] / scale).astype(np.float32)
            typical = self._typical.push(window)
            beats.append(Beat(peak.r, ready_at, window, typical, rr, self.readable_at(peak.r)))
        drop = len(self._x) - self.KEEP
        if drop > 0:
            self._x, self._s = self._x[drop:], self._s[drop:]
            self._start += drop
        return beats

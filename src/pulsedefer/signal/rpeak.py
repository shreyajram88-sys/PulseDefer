"""Online R-peak detector in the style of Pan and Tompkins (1985)."""

from collections import deque
from typing import NamedTuple

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import lfilter

from .filters import FS, Bandpass


class Peak(NamedTuple):
    r: int  # sample index of the R peak
    known_at: int  # number of samples needed to confirm it


class _Candidate(NamedTuple):
    at: int
    energy: float
    slope: float
    r: int


class RPeakDetector:
    RADIUS = int(0.20 * FS)  # a candidate is the energy maximum within +/-200 ms
    ENERGY_WINDOW = int(0.12 * FS)
    LEARN = 3 * FS
    T_WAVE = int(0.36 * FS)
    # The R peak precedes the energy maximum by up to this much (window + filter delay).
    LOOKBACK = int(0.22 * FS)
    THRESHOLD = 0.08  # position between the noise and QRS levels
    T_SLOPE = 0.35  # a T wave is less than this fraction as steep as the last QRS
    MIN_ENERGY = 1e-10
    HISTORY = 2 * RADIUS + LOOKBACK

    def __init__(self) -> None:
        self._qrs_band = Bandpass(5, 15)
        self._diff_zi = np.zeros(1)
        self._energy_zi = np.zeros(self.ENERGY_WINDOW - 1)
        self._signal = np.empty(0)
        self._slope = np.empty(0)
        self._energy = np.empty(0)
        self._start = 0  # absolute index of the first buffered sample
        self._next = 0  # first absolute index not yet examined for a candidate
        self._learned = False
        self._qrs_level = 0.0
        self._noise_level = 0.0
        self._last: _Candidate | None = None
        self._rr: deque[int] = deque(maxlen=8)
        self._skipped: deque[_Candidate] = deque(maxlen=64)

    def push(self, x: np.ndarray) -> list[Peak]:
        """Add band-limited samples and return newly confirmed peaks in time order."""
        band = self._qrs_band(x)
        slope, self._diff_zi = lfilter([1, -1], [1], band, zi=self._diff_zi)
        window = np.full(self.ENERGY_WINDOW, 1 / self.ENERGY_WINDOW)
        energy, self._energy_zi = lfilter(window, [1], slope**2, zi=self._energy_zi)
        self._signal = np.concatenate([self._signal, x])
        self._slope = np.concatenate([self._slope, np.abs(slope)])
        self._energy = np.concatenate([self._energy, energy])

        end = self._start + len(self._energy)
        if not self._learned:
            if end < self.LEARN:
                return []
            seconds = self._energy[: self.LEARN].reshape(3, FS)
            self._qrs_level = float(np.median(seconds.max(axis=1)))
            self._noise_level = float(np.median(seconds))
            self._learned = True

        peaks: list[Peak] = []
        for candidate in self._candidates(end - self.RADIUS):
            self._classify(candidate, peaks)
        self._trim()
        return peaks

    def _candidates(self, stop: int) -> list[_Candidate]:
        lo, hi = self._next - self._start, stop - self._start
        if hi <= lo:
            return []
        self._next = stop
        e = self._energy
        top = maximum_filter1d(e, 2 * self.RADIUS + 1, mode="constant", cval=-np.inf)
        hits = lo + np.flatnonzero((e[lo:hi] == top[lo:hi]) & (e[lo:hi] > self.MIN_ENERGY))
        out = []
        for i in hits:
            if (e[max(0, i - self.RADIUS) : i] == e[i]).any():
                continue  # keep only the first sample of a tie
            back = max(0, i - self.LOOKBACK)
            r = back + int(np.argmax(np.abs(self._signal[back : i + 1])))
            slope = float(self._slope[back : i + 1].max())
            out.append(_Candidate(self._start + int(i), float(e[i]), slope, self._start + r))
        return out

    def _threshold(self) -> float:
        return self._noise_level + self.THRESHOLD * (self._qrs_level - self._noise_level)

    def _classify(self, c: _Candidate, peaks: list[Peak]) -> None:
        self._search_back(c, peaks)
        t_wave = (
            self._last is not None
            and c.at - self._last.at < self.T_WAVE
            and c.slope < self.T_SLOPE * self._last.slope
        )
        if c.energy > self._threshold() and not t_wave:
            self._accept(c, c.at, peaks, weight=0.125)
        else:
            self._noise_level += 0.125 * (c.energy - self._noise_level)
            if not t_wave:
                self._skipped.append(c)

    def _search_back(self, now: _Candidate, peaks: list[Peak]) -> None:
        """After an unusually long gap, accept the best skipped candidate."""
        if self._last is None:
            return
        typical = float(np.mean(self._rr)) if self._rr else FS
        gap = now.at - self._last.at
        if gap > 1.66 * typical and self._skipped:
            best = max(self._skipped, key=lambda c: c.energy)
            if best.energy > 0.5 * self._threshold():
                self._accept(best, now.at, peaks, weight=0.25)
        if now.at - self._last.at > 2 * FS:
            self._qrs_level *= 0.5  # recover after an artifact inflated the level

    def _accept(self, c: _Candidate, now: int, peaks: list[Peak], weight: float) -> None:
        capped = min(c.energy, 4 * self._qrs_level)
        self._qrs_level += weight * (capped - self._qrs_level)
        if self._last is not None:
            if c.r - self._last.r < self.RADIUS:
                return
            self._rr.append(c.at - self._last.at)
        self._last = c
        self._skipped = deque((s for s in self._skipped if s.at > c.at), maxlen=64)
        peaks.append(Peak(c.r, max(now + self.RADIUS + 1, self.LEARN)))

    def _trim(self) -> None:
        drop = self._next - self.HISTORY - self._start
        if drop > 0:
            self._signal = self._signal[drop:]
            self._slope = self._slope[drop:]
            self._energy = self._energy[drop:]
            self._start += drop

"""Mark stretches of signal that are too noisy to trust, using past samples only.

A missed beat never reaches the deferral step, so noise can hide errors. Once a second,
the gate looks at the last 10 seconds and calls them UNREADABLE if either
- fast fuzz (20-40 Hz) is strong compared with the heartbeat band (5-15 Hz), or
- heartbeats do not stand out from the signal between them.
Muscle noise mostly trips the first rule; electrode motion mostly trips the second.
"""

from collections import deque

import numpy as np
from scipy.signal import lfilter

from .filters import FS, Bandpass

SECONDS = 10
# Fast rhythm leaves less quiet between beats. Using the 40th percentile as "quiet", not the
# median, more than halved the clean fast beats marked in training patients.
QUIET = 0.4
# Set on clean calibration recordings by evaluation/quality.py; together they mark 1% of time.
MAX_FUZZ = 0.8457
MIN_CONTRAST = 16.1384


class SignalQuality:
    SMOOTH = int(0.12 * FS)
    MIN_ENERGY = 1e-10  # below this the lead is flat, as in RPeakDetector

    def __init__(self) -> None:
        self._heart = Bandpass(5, 15)
        self._fuzz = Bandpass(20, 40)
        self._last = np.zeros(1)
        self._smooth_zi = np.zeros(self.SMOOTH - 1)
        self._pending = np.empty((3, 0))  # heart power, fuzz power, slope energy
        self._recent: deque[np.ndarray] = deque(maxlen=SECONDS)
        self.fuzz: list[float] = []  # one value per finished second
        self.contrast: list[float] = []
        self._readable: list[bool] = []

    def push(self, x: np.ndarray) -> None:
        """Add band-limited samples, the same ones the R-peak detector sees."""
        heart = self._heart(x)
        slope = np.diff(np.concatenate([self._last, heart]))
        self._last = heart[-1:]
        taps = np.full(self.SMOOTH, 1 / self.SMOOTH)
        energy, self._smooth_zi = lfilter(taps, [1], slope**2, zi=self._smooth_zi)
        new = np.stack([heart**2, self._fuzz(x) ** 2, energy])
        self._pending = np.concatenate([self._pending, new], axis=1)
        while self._pending.shape[1] >= FS:
            self._recent.append(self._pending[:, :FS])
            self._pending = self._pending[:, FS:]
            self._judge()

    def _judge(self) -> None:
        heart, fuzz, energy = np.concatenate(self._recent, axis=1)
        flat = self._recent[-1][2].max() < self.MIN_ENERGY
        quiet, top = np.quantile(energy[::4], [QUIET, 0.97])
        self.fuzz.append(float(fuzz.sum() / max(heart.sum(), 1e-12)))
        self.contrast.append(float(top / max(quiet, 1e-12)))
        self._readable.append(
            not flat and self.fuzz[-1] <= MAX_FUZZ and self.contrast[-1] >= MIN_CONTRAST
        )

    @property
    def readable(self) -> np.ndarray:
        """One verdict per finished second."""
        return np.array(self._readable, dtype=bool)

    def readable_at(self, samples: int) -> bool:
        """Latest verdict once `samples` samples have arrived; False before the first one."""
        second = samples // FS - 1
        return second >= 0 and self._readable[second]

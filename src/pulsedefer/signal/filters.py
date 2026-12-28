"""Causal filters with carried state: output never depends on chunk boundaries."""

import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfilt_zi

FS = 360


def to_model_rate(x: np.ndarray, fs: int) -> np.ndarray:
    """Resample a stored recording to 360 Hz. This stands in for the device's ADC."""
    if fs == FS:
        return np.asarray(x, dtype=np.float64)
    g = np.gcd(FS, fs)
    return resample_poly(x, FS // g, fs // g, padtype="line")


class Bandpass:
    """Causal Butterworth bandpass, started at steady state to avoid an offset step."""

    def __init__(self, low: float, high: float, order: int = 2):
        self._sos = butter(order, [low, high], "bandpass", fs=FS, output="sos")
        self._zi: np.ndarray | None = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self._zi is None:
            self._zi = sosfilt_zi(self._sos) * x[0]
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)
        return y


class RunningScale:
    """Exponentially weighted RMS using past samples only."""

    def __init__(self, seconds: float = 10.0):
        self._keep = float(np.exp(-1 / (seconds * FS)))
        self._power = np.zeros(1)
        self._weight = np.zeros(1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        b, a = [1 - self._keep], [1, -self._keep]
        power, self._power = lfilter(b, a, x**2, zi=self._power)
        # The same filter applied to ones corrects the start-up bias.
        weight, self._weight = lfilter(b, a, np.ones(len(x)), zi=self._weight)
        return np.sqrt(power / weight)

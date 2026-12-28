"""Add real recorded noise from the MIT-BIH Noise Stress Test Database (NSTDB).

SNR follows PhysioNet's `nst` tool: signal power is (QRS peak-to-peak)^2 / 8 and noise
power is the squared typical RMS of one-second chunks after removing each chunk's mean.
"""

from functools import lru_cache

import numpy as np

from pulsedefer.data.download import dataset_dir
from pulsedefer.signal.filters import FS

KINDS = ("bw", "ma", "em")  # baseline wander, muscle artifact, electrode motion


@lru_cache
def recording(kind: str, half: str = "test") -> np.ndarray:
    """Half of a noise recording: the first is for development, the second for testing."""
    if half not in ("develop", "test"):
        raise ValueError("half must be 'develop' or 'test'")
    import wfdb

    rec = wfdb.read_record(str(dataset_dir("nstdb") / kind), layout="uniform", channels=[0])
    x = rec.signals.values[:, 0]
    middle = len(x) // 2
    return x[:middle] if half == "develop" else x[middle:]


def _trimmed_mean(v: np.ndarray) -> float:
    v, cut = np.sort(v), int(0.05 * len(v))
    return float(v[cut : len(v) - cut].mean())


def signal_power(x: np.ndarray, r_peaks: np.ndarray) -> float:
    half = int(0.05 * FS)
    inside = r_peaks[(r_peaks >= half) & (r_peaks < len(x) - half)][:300]
    around = x[inside[:, None] + np.arange(-half, half + 1)]
    return _trimmed_mean(np.ptp(around, axis=1)) ** 2 / 8


def noise_power(n: np.ndarray) -> float:
    chunks = n[: len(n) // FS * FS].reshape(-1, FS)[:300]
    return _trimmed_mean(chunks.std(axis=1)) ** 2


def add_noise(
    x: np.ndarray, r_peaks: np.ndarray, noise: np.ndarray, snr_db: float, offset: int
) -> np.ndarray:
    """Add noise throughout. Noise shorter than x is mirrored, which avoids jumps."""
    loop = np.concatenate([noise, noise[::-1]])
    n = loop[(offset + np.arange(len(x))) % len(loop)]
    gain = np.sqrt(signal_power(x, r_peaks) / (noise_power(noise) * 10 ** (snr_db / 10)))
    return x + gain * (n - n[0])

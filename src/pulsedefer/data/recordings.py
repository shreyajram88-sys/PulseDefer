"""Load development recordings and pair detected beats with reference beats."""

import numpy as np
import wfdb

from pulsedefer.signal.filters import FS, to_model_rate
from pulsedefer.signal.rpeak import RPeakDetector

from .download import dataset_dir
from .labels import aami_class

TOLERANCE = int(0.15 * FS)


def match(reference: np.ndarray, detected: np.ndarray) -> list[tuple[int, int]]:
    """Pair sorted beats one to one within 150 ms; returns (reference, detected) indices."""
    pairs, i, j = [], 0, 0
    while i < len(reference) and j < len(detected):
        gap = detected[j] - reference[i]
        if abs(gap) <= TOLERANCE:
            closer_next = j + 1 < len(detected) and abs(detected[j + 1] - reference[i]) < abs(gap)
            if closer_next:
                j += 1
                continue
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif gap < 0:
            j += 1
        else:
            i += 1
    return pairs


def load(
    source: str, record: str, channel: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Raw signal at 360 Hz, beat positions, beat symbols, and a mask of scored samples."""
    path = str(dataset_dir(source) / record)
    rec = wfdb.read_record(path, layout="uniform", channels=[channel])
    ann = wfdb.read_annotations(path, annotator="atr")
    fs = rec.metadata.fs
    x = to_model_rate(rec.signals.values[:, 0], int(fs))
    at = np.round(np.asarray(ann.sample_indices) * FS / fs).astype(int)
    symbols = np.array(ann.symbols)
    # One SVDB annotation falls on the final boundary, hence the length check.
    keep = np.array([aami_class(s) is not None for s in symbols]) & (at < len(x))
    scored = np.ones(len(x), dtype=bool)
    scored[: RPeakDetector.LEARN] = False
    scored[-FS:] = False
    # Ventricular flutter has no separate beats to find.
    for a, b in zip(at[symbols == "["], at[symbols == "]"], strict=True):
        scored[a:b] = False
    return x, at[keep], symbols[keep], scored

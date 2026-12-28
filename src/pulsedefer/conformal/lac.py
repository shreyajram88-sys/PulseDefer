"""Class-conditional conformal thresholds that count patients, not beats.

Hierarchical conformal prediction (Lee, Barber and Willett, arXiv 2306.06342): each
calibration patient gets equal weight, and one extra share stands for the unseen patient.
The guarantee is for a random beat of a given class from a new, exchangeable patient. It
does not cover beats the detector missed, or patients unlike those in calibration.
"""

import numpy as np

ALPHA = 0.10


def weighted_threshold(score: np.ndarray, patient: np.ndarray, alpha: float) -> float:
    """Smallest score covering 1 - alpha, or infinity if there are too few patients."""
    if len(score) == 0:
        return float("inf")
    _, index, counts = np.unique(patient, return_inverse=True, return_counts=True)
    weight = 1 / ((len(counts) + 1) * counts[index])
    order = np.argsort(score, kind="stable")
    reached = np.cumsum(weight[order]) >= 1 - alpha - 1e-9
    return float(score[order][np.argmax(reached)]) if reached.any() else float("inf")


def calibrate(
    prob: np.ndarray, y: np.ndarray, patient: np.ndarray, alpha: float = ALPHA
) -> np.ndarray:
    """One threshold per class on the score 1 - p(true class). Ignores y == -1."""
    return np.array(
        [
            weighted_threshold(1 - prob[y == k, k], patient[y == k], alpha)
            for k in range(prob.shape[1])
        ]
    )


def prediction_sets(prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Boolean (n, classes). A beat is automated only when exactly one class remains."""
    return 1 - prob <= thresholds

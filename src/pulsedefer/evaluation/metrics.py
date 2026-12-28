"""End-to-end beat metrics, kept per patient so patients can be resampled."""

import numpy as np

from pulsedefer.data.labels import CLASSES

K = len(CLASSES)


def patient_confusion(
    y: np.ndarray, pred: np.ndarray, patient: np.ndarray, missed: np.ndarray
) -> np.ndarray:
    """Counts of shape (patients, K + 1, K + 1), indexed [patient, truth, prediction].

    The last truth row holds detections with no real beat (y == -1). The last
    prediction column holds real beats the detector missed.
    """
    cm = np.zeros((len(missed), K + 1, K + 1), dtype=np.int64)
    np.add.at(cm, (patient, np.where(y < 0, K, y), pred), 1)
    cm[:, :K, K] = missed
    return cm


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)


def scores(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Per-class sensitivity, precision and F1 from counts of shape (..., K+1, K+1)."""
    hit = np.diagonal(cm, axis1=-2, axis2=-1)[..., :K]
    truth, predicted = cm.sum(axis=-1)[..., :K], cm.sum(axis=-2)[..., :K]
    return {
        "sensitivity": _ratio(hit, truth),
        "precision": _ratio(hit, predicted),
        "f1": _ratio(2 * hit, truth + predicted),
    }


def summarize(cm: np.ndarray, resamples: int = 2000, seed: int = 0, min_beats: int = 10) -> dict:
    """Pooled scores with 95% patient-bootstrap intervals, plus patient averages."""
    pooled = scores(cm.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(cm), size=(resamples, len(cm)))
    weights = np.stack([np.bincount(d, minlength=len(cm)) for d in draws])
    boot_cm = np.einsum("bp,pij->bij", weights, cm)
    boot = scores(boot_cm)

    def interval(values: np.ndarray) -> list[float]:
        return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]

    out: dict = {
        "macro_f1": round(float(pooled["f1"].mean()), 4),
        "macro_f1_ci": interval(boot["f1"].mean(axis=1)),
        "classes": {},
    }
    truth = cm[:, :K].sum(axis=2)
    per_patient = scores(cm)["sensitivity"]
    for k, c in enumerate(CLASSES):
        enough = truth[:, k] >= min_beats
        present = boot_cm[:, k].sum(axis=1) > 0
        entry: dict = {"beats": int(truth[:, k].sum()), "patients": int((truth[:, k] > 0).sum())}
        for name in ("sensitivity", "precision", "f1"):
            entry[name] = round(float(pooled[name][k]), 4)
            entry[f"{name}_ci"] = interval(boot[name][present, k]) if present.any() else None
        entry["patient_mean_sensitivity"] = (
            round(float(per_patient[enough, k].mean()), 4) if enough.any() else None
        )
        out["classes"][c] = entry
    return out

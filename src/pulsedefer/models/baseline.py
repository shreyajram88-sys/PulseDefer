"""Gradient-boosted trees on beat timing and simple shape. The CNN must beat this.

Settings are chosen by cross-validation over training patients. Validation is
scored once, with the chosen settings, by the `final` command.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from pulsedefer.data.beats import Beats, load_beats
from pulsedefer.data.download import data_root
from pulsedefer.data.labels import CLASSES
from pulsedefer.evaluation.metrics import patient_confusion, summarize

REPO = Path(__file__).parents[3]
R = 126  # R peak position in the window
CONFIGS = {
    "timing": {"features": "timing", "weight": 0.0},
    "shape": {"features": "shape", "weight": 0.0},
    "both": {"features": "both", "weight": 0.0},
    "both_sqrt": {"features": "both", "weight": 0.5},
    "both_balanced": {"features": "both", "weight": 1.0},
}


def features(beats: Beats, kind: str) -> np.ndarray:
    w = beats.window
    qrs = w[:, R - 36 : R + 54]
    size = np.abs(qrs).max(axis=1, keepdims=True) + 1e-6
    shape = [
        w.reshape(len(w), 34, 9).mean(axis=2),  # 25 ms averages
        qrs.max(axis=1, keepdims=True),
        qrs.min(axis=1, keepdims=True),
        (np.abs(qrs) > 0.5 * size).mean(axis=1, keepdims=True),  # QRS width
        (np.abs(qrs) / size).mean(axis=1, keepdims=True),  # QRS area
        np.abs(np.diff(qrs, axis=1)).max(axis=1, keepdims=True) / size,  # steepness
    ]
    parts = {"timing": [beats.rr], "shape": shape, "both": [beats.rr, *shape]}[kind]
    return np.concatenate(parts, axis=1)


def fit(x: np.ndarray, y: np.ndarray, weight: float) -> HistGradientBoostingClassifier:
    """Weight each class by (inverse frequency) ** weight; 0 means unweighted."""
    real = y >= 0  # detections with no beat have no class to learn
    x, y = x[real], y[real]
    w = (len(y) / np.bincount(y)) ** weight
    # Early stopping would hold out random beats, which leaks patients.
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, l2_regularization=1.0, early_stopping=False, random_state=0
    )
    return model.fit(x, y, sample_weight=w[y])


def report(beats: Beats, prob: np.ndarray) -> dict:
    pred = prob.argmax(axis=1)
    out = summarize(patient_confusion(beats.y, pred, beats.patient, beats.missed))
    for k, c in enumerate(CLASSES):
        # Ranks detected beats only; missed beats have no score to rank.
        out["classes"][c]["pr_auc"] = round(
            float(average_precision_score(beats.y == k, prob[:, k])), 4
        )
    if beats.fusion.any():
        called_v = pred[beats.fusion] == CLASSES.index("V")
        out["fusion"] = {"beats": len(called_v), "called_v": round(float(called_v.mean()), 4)}
    return out


def fold_indices(beats: Beats) -> list[tuple[np.ndarray, np.ndarray]]:
    """Five patient-disjoint folds, balanced by class."""
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    return list(folds.split(np.zeros(len(beats.y)), beats.y, beats.patient))


def _load_worker() -> None:
    global _beats, _folds
    _beats = load_beats("train")
    _folds = fold_indices(_beats)


def _run_fold(job: tuple[str, int]) -> np.ndarray:
    name, fold = job
    train, test = _folds[fold]
    x = features(_beats, CONFIGS[name]["features"])
    with threadpool_limits(2):
        model = fit(x[train], _beats.y[train], CONFIGS[name]["weight"])
        return model.predict_proba(x[test])


def out_of_fold(beats: Beats, names: list[str]) -> dict[str, np.ndarray]:
    """Class probabilities for every beat from a model that never saw its patient."""
    folds = fold_indices(beats)
    jobs = [(name, k) for name in names for k in range(len(folds))]
    # Folds run side by side because one fit barely gains from extra threads.
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1), initializer=_load_worker) as pool:
        parts = dict(zip(jobs, pool.map(_run_fold, jobs), strict=True))
    out = {name: np.zeros((len(beats.y), len(CLASSES))) for name in names}
    for (name, k), prob in parts.items():
        out[name][folds[k][1]] = prob
    return out


def show(name: str, r: dict) -> None:
    print(f"{name:14} macro-F1 {r['macro_f1']:.3f} {r['macro_f1_ci']}", r.get("fusion", ""))
    for c, v in r["classes"].items():
        print(
            f"   {c} sens {v['sensitivity']:.3f} {v['sensitivity_ci']} prec {v['precision']:.3f} "
            f"{v['precision_ci']} pr-auc {v['pr_auc']:.3f} "
            f"patient-mean sens {v['patient_mean_sensitivity']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["cv", "final"])
    command = parser.parse_args().command
    cv_path, final_path = (REPO / "reports" / f"baseline_{n}.json" for n in ("cv", "val"))
    train = load_beats("train")

    if command == "cv":
        prob = out_of_fold(train, list(CONFIGS))
        results = {name: report(train, p) for name, p in prob.items()}
        for name, result in results.items():
            show(name, result)
        best = max(results, key=lambda n: results[n]["macro_f1"])
        cv_path.write_text(json.dumps({"chosen": best, "results": results}, indent=1) + "\n")
        np.save(data_root() / "processed" / "baseline_oof.npy", prob[best])
        print("chosen:", best)
        return

    name = json.loads(cv_path.read_text())["chosen"]
    config = CONFIGS[name]
    model = fit(features(train, config["features"]), train.y, config["weight"])
    val = load_beats("val")
    result = report(val, model.predict_proba(features(val, config["features"])))
    show(f"val {name}", result)
    final_path.write_text(json.dumps({"config": name, "result": result}, indent=1) + "\n")
    model_path = data_root() / "models" / "baseline.joblib"
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path)


if __name__ == "__main__":
    main()

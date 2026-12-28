"""Compare models on the same held-out patients, including S beats inside fast runs."""

import json
from pathlib import Path

import numpy as np

from pulsedefer.data.beats import Beats, load_beats
from pulsedefer.data.download import data_root
from pulsedefer.evaluation.metrics import patient_confusion, scores
from pulsedefer.models.baseline import report, show

REPO = Path(__file__).parents[3]
SEEDS = (0, 1, 2)


def in_run(beats: Beats) -> np.ndarray:
    """S beats whose previous beat, in the same patient, is also S."""
    s = beats.y == 1
    same = np.r_[False, beats.patient[1:] == beats.patient[:-1]]
    return s & np.r_[False, s[:-1]] & same


def run_sensitivity(beats: Beats, prob: np.ndarray) -> dict[str, float]:
    called, run = prob.argmax(axis=1) == 1, in_run(beats)
    return {
        "in_run": round(float(called[run].mean()), 4),
        "other": round(float(called[(beats.y == 1) & ~run].mean()), 4),
    }


def paired_gain(beats: Beats, old: np.ndarray, new: np.ndarray) -> list[float]:
    """95% patient-bootstrap interval for the change in macro-F1."""
    a, b = (
        patient_confusion(beats.y, p.argmax(axis=1), beats.patient, beats.missed)
        for p in (old, new)
    )
    n = len(beats.subjects)
    draws = np.random.default_rng(0).integers(n, size=(2000, n))
    gain = [
        scores(b[i].sum(axis=0))["f1"].mean() - scores(a[i].sum(axis=0))["f1"].mean() for i in draws
    ]
    return [round(float(v), 4) for v in np.percentile(gain, [2.5, 97.5])]


def v_detail(beats: Beats, prob: np.ndarray) -> dict[str, float]:
    """What detected V beats are called, and how many patients are badly served."""
    v, pred = beats.y == 2, prob.argmax(axis=1)
    n = np.bincount(beats.patient[v], minlength=len(beats.subjects))
    hit = np.bincount(beats.patient[v & (pred == 2)], minlength=len(beats.subjects))
    enough = n >= 10
    return {
        "called_S": round(float((pred[v] == 1).mean()), 4),
        "called_N": round(float((pred[v] == 0).mean()), 4),
        "patients_10plus": int(enough.sum()),
        "patients_below_half": int((hit[enough] < 0.5 * n[enough]).sum()),
    }


def main() -> None:
    beats, folder = load_beats("train"), data_root() / "processed"
    baseline = np.load(folder / "baseline_oof.npy")
    results = {
        "baseline": {**report(beats, baseline), "s_sensitivity": run_sensitivity(beats, baseline)}
    }
    means = {}
    for name in ("single", "memory", "memory_typical"):
        probs = [np.load(folder / f"net_{name}_s{s}_oof.npy") for s in SEEDS]
        f1 = [report(beats, p)["macro_f1"] for p in probs]
        mean = means[name] = np.mean(probs, axis=0)
        results[name] = {
            **report(beats, mean),
            "macro_f1_by_seed": f1,
            "s_sensitivity": run_sensitivity(beats, mean),
            "s_in_run_by_seed": [run_sensitivity(beats, p)["in_run"] for p in probs],
            "gain_over_baseline_ci": paired_gain(beats, baseline, mean),
        }
        previous = {"memory": "single", "memory_typical": "memory"}.get(name)
        if previous:
            results[name][f"gain_over_{previous}_ci"] = paired_gain(beats, means[previous], mean)
    for name, prob in (("baseline", baseline), *means.items()):
        results[name]["v_detail"] = v_detail(beats, prob)
    for name, r in results.items():
        show(name, r)
        extra = (
            "s_sensitivity",
            "macro_f1_by_seed",
            "s_in_run_by_seed",
            "gain_over_baseline_ci",
            "gain_over_single_ci",
            "gain_over_memory_ci",
            "v_detail",
        )
        print("  ", {k: r[k] for k in extra if k in r})
    path = REPO / "reports" / "network_cv.json"
    path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Compare deferral policies at fixed budgets.

Thresholds and the winner come from calibration patients. Validation only reports.
"""

import json
from pathlib import Path

import numpy as np

from pulsedefer.conformal.lac import calibrate, prediction_sets
from pulsedefer.conformal.policy import automated, sustained_fast
from pulsedefer.data.beats import Beats, load_beats
from pulsedefer.data.download import data_root

REPO = Path(__file__).parents[3]
BUDGETS = (0.10, 0.15, 0.20)
DECISION_BUDGET = 0.20
POLICIES = ("softmax", "softmax_fast", "lac_fast")
ALPHAS = np.round(np.r_[np.arange(0.005, 0.1, 0.005), np.arange(0.1, 0.61, 0.01)], 3)


def network(split: str) -> np.ndarray:
    """Mean probabilities of the three memory networks."""
    folder = data_root() / "processed"
    return np.mean(
        [np.load(folder / f"net_memory_typical_s{s}_{split}.npy") for s in range(3)], axis=0
    )


class Split:
    def __init__(self, name: str, suffix: str | None = None):
        self.beats: Beats = load_beats(name)
        self.prob = network(suffix or name)
        self.pred = self.prob.argmax(axis=1)
        self.fast = sustained_fast(self.beats.rr[:, 0], self.beats.patient)


def settings(policy: str, calib: Split) -> list:
    """Every operating point to consider, from most to least cautious."""
    if policy == "lac_fast":
        b = calib.beats
        return [calibrate(calib.prob, b.y, b.patient, a) for a in ALPHAS]
    return list(np.quantile(calib.prob.max(axis=1), np.linspace(0.6, 0, 601)))


def apply(policy: str, setting, split: Split) -> np.ndarray:
    """True where a beat is automated. Unreadable signal is deferred under every policy."""
    readable = split.beats.readable
    if policy == "lac_fast":
        return readable & automated(split.prob, prediction_sets(split.prob, setting), split.fast)
    auto = readable & (split.prob.max(axis=1) >= setting)
    return auto if policy == "softmax" else auto & ~(split.fast & (split.pred == 0))


def counts(split: Split, auto: np.ndarray) -> np.ndarray:
    """Per patient: detections, deferred, then (beats, silent errors) for N, S and V.

    A missed beat is silent unless the gate marked that stretch UNREADABLE.
    """
    b, n = split.beats, len(split.beats.subjects)
    wrong = auto & (split.pred != b.y)
    unseen = b.missed - b.missed_unreadable

    def per(mask: np.ndarray) -> np.ndarray:
        return np.bincount(b.patient[mask], minlength=n)

    columns = [per(np.ones(len(auto), dtype=bool)), per(~auto)]
    for k in range(3):
        columns += [per(b.y == k) + b.missed[:, k], per(wrong & (b.y == k)) + unseen[:, k]]
    return np.stack(columns, axis=1)


def rates(c: np.ndarray) -> dict[str, float]:
    """Pooled rates from counts summed over patients (last axis is the count column)."""
    n, s, v = (c[..., 3 + 2 * k] / np.maximum(c[..., 2 + 2 * k], 1) for k in range(3))
    return {
        "deferred": c[..., 1] / c[..., 0],
        "silent_all": c[..., 3::2].sum(-1) / c[..., 2::2].sum(-1),
        "silent_N": n,
        "silent_S": s,
        "silent_V": v,
        "silent_SV_mean": (s + v) / 2,
    }


def rounded(c: np.ndarray) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in rates(c.sum(axis=0)).items()}


def by_patient(split: Split, auto: np.ndarray) -> dict[str, dict]:
    """S and V recall and deferral for each patient, and what the V beats were called."""
    b, out = split.beats, {}
    for p, subject in enumerate(b.subjects):
        own = b.patient == p
        row: dict = {"deferred": round(float((~auto[own]).mean()), 4)}
        for k, c in ((1, "S"), (2, "V")):
            beats = own & (b.y == k)
            if beats.any():
                called = np.bincount(split.pred[beats], minlength=3).tolist()
                row[c] = {
                    "detected": int(beats.sum()),
                    "missed_by_detector": int(b.missed[p, k]),
                    "called": dict(zip("NSV", called, strict=True)),
                    "recall_of_detected": round(called[k] / int(beats.sum()), 4),
                    "deferred": round(float((~auto[beats]).mean()), 4),
                    "automated_wrong": int((auto[beats] & (split.pred[beats] != k)).sum()),
                }
        out[str(subject)] = row
    return out


def main() -> None:
    calib = Split("calib")
    chosen: dict[tuple[str, float], object] = {}
    curves: dict[str, dict[str, list]] = {p: {"calib": []} for p in POLICIES}
    result: dict = {
        "policy_in_use": "softmax_fast",
        "decision_rule": "lowest silent_SV_mean at 20% deferral on calibration; ties to simpler",
        "note": (
            "All policies include the signal-quality gate. With it, the 120 bpm rule changes no "
            "S or V silent error at the 20% budget. It stays as a safety rule, not as a "
            "calibration result; it was motivated by validation patient svdb-865."
        ),
    }
    for policy in POLICIES:
        points = [(s, counts(calib, apply(policy, s, calib))) for s in settings(policy, calib)]
        curves[policy]["calib"] = [rounded(c) for _, c in points]
        for budget in BUDGETS:
            allowed = [(s, c) for s, c in points if rates(c.sum(axis=0))["deferred"] <= budget]
            if allowed:
                best = min(allowed, key=lambda sc: rates(sc[1].sum(axis=0))["silent_SV_mean"])
                chosen[policy, budget] = best[0]

    table: dict = {}
    for policy in POLICIES:
        for budget in BUDGETS:
            key = f"{policy}@{budget:.2f}"
            setting = chosen.get((policy, budget))
            if setting is None:
                table[key] = None
                continue
            table[key] = {
                "setting": np.round(np.asarray(setting, dtype=float), 5).tolist(),
                "calib": rounded(counts(calib, apply(policy, setting, calib))),
            }
    result["table"] = table

    usable = [p for p in POLICIES if (p, DECISION_BUDGET) in chosen]
    score = {p: table[f"{p}@{DECISION_BUDGET:.2f}"]["calib"]["silent_SV_mean"] for p in usable}
    result["winner_on_calibration"] = min(score, key=score.get)
    draws = np.random.default_rng(0).integers(30, size=(4000, 30))
    boot = {
        p: rates(counts(calib, apply(p, chosen[p, DECISION_BUDGET], calib))[draws].sum(axis=1))
        for p in usable
    }
    result["paired_difference_ci"] = {
        f"{a} minus {b}": np.percentile(
            boot[a]["silent_SV_mean"] - boot[b]["silent_SV_mean"], [2.5, 97.5]
        )
        .round(4)
        .tolist()
        for a, b in (
            ("softmax", "softmax_fast"),
            ("softmax_fast", "lac_fast"),
            ("softmax", "lac_fast"),
        )
        if a in boot and b in boot
    }
    print("winner on calibration:", result["winner_on_calibration"], result["paired_difference_ci"])

    # The choice above is final before validation is loaded.
    val = Split("val")
    for policy in POLICIES:
        curves[policy]["val"] = [
            rounded(counts(val, apply(policy, s, val))) for s in settings(policy, calib)
        ]
    for (policy, budget), setting in chosen.items():
        table[f"{policy}@{budget:.2f}"]["val"] = rounded(counts(val, apply(policy, setting, val)))
    for key, row in table.items():
        for split in ("calib", "val"):
            print(f"{key:19} {split:5}", row[split] if row else "budget not reachable")
    result["validation_by_patient"] = by_patient(
        val, apply("softmax_fast", chosen["softmax_fast", DECISION_BUDGET], val)
    )
    result["curves"] = curves
    path = REPO / "reports" / "deferral.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""The one-time locked tests. Everything they report was fixed before DS2 was run.

    final freeze            record every setting and a fingerprint of every model file
    final predict <split>   run recordings through the live pipeline and the networks
    final score <split>     compare with the reference labels and write the report

`val` is a rehearsal and writes outside the repository. `ds2` and `incart` each need a clean
checkout of their tag, model files that match the fingerprints, and no earlier result. INCART
also needs signal, model and policy code identical to the DS2 freeze.
"""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pulsedefer.conformal import policy
from pulsedefer.data.beats import Beats, assemble, beats_path, label_record, load_beats
from pulsedefer.data.download import data_root
from pulsedefer.signal import quality
from pulsedefer.signal.rpeak import RPeakDetector

REPO = Path(__file__).parents[3]
TAGS = {"ds2": "ds2-freeze", "incart": "incart-freeze"}
FROZEN_CODE = ("signal", "models", "conformal")
FROZEN = REPO / "manifests" / "frozen.json"
MODELS = [*(f"net_memory_typical_s{s}.pt" for s in range(3)), "baseline.joblib"]


def settings() -> dict:
    folder = data_root() / "models"
    return {
        "policy": {
            "min_confidence": policy.MIN_CONFIDENCE,
            "fast_bpm": policy.FAST_BPM,
            "fast_run_beats": policy.RUN,
        },
        "quality_gate": {
            "seconds": quality.SECONDS,
            "quiet_quantile": quality.QUIET,
            "max_fuzz": quality.MAX_FUZZ,
            "min_contrast": quality.MIN_CONTRAST,
        },
        "detector": {
            "threshold": RPeakDetector.THRESHOLD,
            "t_slope": RPeakDetector.T_SLOPE,
        },
        "models_sha256": {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in MODELS
        },
    }


def report_path(split: str) -> Path:
    if split in TAGS:
        return REPO / "reports" / f"final_{split}.json"
    return data_root() / "processed" / f"rehearsal_{split}.json"


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def check_frozen(split: str) -> str:
    """Return the frozen commit, or stop if anything differs from it."""
    if settings() != json.loads(FROZEN.read_text(encoding="utf-8")):
        raise SystemExit("Settings or model files differ from manifests/frozen.json.")
    if git("status", "--porcelain"):
        raise SystemExit("There are uncommitted changes.")
    head = git("rev-parse", "HEAD")
    if head != git("rev-parse", f"{TAGS[split]}^{{commit}}"):
        raise SystemExit(f"This is not the commit tagged {TAGS[split]}.")
    paths = [f"src/pulsedefer/{name}" for name in FROZEN_CODE]
    if git("diff", "--name-only", TAGS["ds2"], "HEAD", "--", *paths, "manifests/frozen.json"):
        raise SystemExit("Signal, model or policy code changed after the DS2 freeze.")
    return head


def items_for(split: str) -> list[dict]:
    if split == "val":
        splits = json.loads((REPO / "manifests" / "splits.json").read_text(encoding="utf-8"))
        return splits["splits"][split]
    from pulsedefer.data.build import channel_index
    from pulsedefer.data.splits import mitdb_subject

    if split == "incart":
        manifest = json.loads((REPO / "manifests" / "incart.json").read_text(encoding="utf-8"))
        return [
            {
                "source": "incartdb",
                "record": r,
                "subject": subject,
                "channel": channel_index("incartdb", r),
            }
            for subject, records in manifest["patients"].items()
            for r in records
        ]
    manifest = json.loads((REPO / "manifests" / "mitdb.json").read_text(encoding="utf-8"))
    return [
        {
            "source": "mitdb",
            "record": r,
            "subject": mitdb_subject(r, manifest),
            "channel": channel_index("mitdb", r),
        }
        for r in manifest["locked_test"]
    ]


def by_subject(beats: Beats) -> Beats:
    """Join recordings of the same person, so that people, not recordings, are resampled."""
    subjects, person = np.unique(beats.subjects, return_inverse=True)

    def total(rows: np.ndarray) -> np.ndarray:
        out = np.zeros((len(subjects), *rows.shape[1:]), dtype=rows.dtype)
        np.add.at(out, person, rows)
        return out

    return beats._replace(
        patient=person[beats.patient],
        subjects=subjects,
        missed=total(beats.missed),
        missed_unreadable=total(beats.missed_unreadable),
        unreadable_time=total(beats.unreadable_time) / np.bincount(person),
    )


def predict(split: str) -> None:
    from pulsedefer.evaluation.stress import networks
    from pulsedefer.models.train import predict as run_network

    out = beats_path(f"final_{split}")
    if split in TAGS:
        check_frozen(split)
        if out.exists() or report_path(split).exists():
            raise SystemExit(f"{split} has already been used. It is a one-time test.")
    items = items_for(split)
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        beats = assemble(items, list(pool.map(label_record, items)))
    everyone = np.ones(len(items), dtype=bool)
    prob = np.mean([run_network(m, beats, everyone) for m in networks()], axis=0)
    np.savez(out, prob=prob, **beats._asdict())
    print(f"{split}: {len(items)} recordings, {len(beats.y)} detections saved")


def policy_report(beats: Beats, prob: np.ndarray, auto: np.ndarray) -> dict:
    """Deferral and silent errors with 95% patient-bootstrap intervals."""
    from pulsedefer.evaluation.risk_coverage import counts, rates

    c = counts(SimpleNamespace(beats=beats, pred=prob.argmax(axis=1)), auto)
    draws = np.random.default_rng(0).integers(len(c), size=(2000, len(c)))
    boot, total = rates(c[draws].sum(axis=1)), rates(c.sum(axis=0))
    return {
        k: {
            "value": round(float(total[k]), 4),
            "ci": [round(float(x), 4) for x in np.percentile(boot[k], [2.5, 97.5])],
        }
        for k in total
        if k != "silent_SV_mean"
    }


def score(split: str) -> None:
    path, commit = report_path(split), None
    if split in TAGS:
        commit = check_frozen(split)
        if path.exists():
            raise SystemExit(f"{split} has already been scored. It is a one-time test.")

    import joblib

    from pulsedefer.evaluation.compare import paired_gain, run_sensitivity, v_detail
    from pulsedefer.evaluation.risk_coverage import by_patient, counts
    from pulsedefer.models.baseline import CONFIGS, features, report, show

    beats = load_beats(f"final_{split}")
    with np.load(beats_path(f"final_{split}")) as f:
        prob = f["prob"]
    chosen = json.loads((REPO / "reports" / "baseline_cv.json").read_text())["chosen"]
    model = joblib.load(data_root() / "models" / "baseline.joblib")
    baseline = model.predict_proba(features(beats, CONFIGS[chosen]["features"]))

    # Each recording is its own stream; people are only joined for counting.
    real, fast = beats.y >= 0, policy.sustained_fast(beats.rr[:, 0], beats.patient)
    recordings, beats = len(beats.subjects), by_subject(beats)
    never = np.zeros(len(fast), dtype=bool)
    open_gate = beats._replace(
        readable=np.ones(len(fast), dtype=bool), missed_unreadable=np.zeros_like(beats.missed)
    )
    auto = policy.decide(prob, fast, beats.readable)
    used = SimpleNamespace(beats=beats, pred=prob.argmax(axis=1))
    patients, silent = by_patient(used, auto), counts(used, auto)
    for p, row in enumerate(patients.values()):
        row["beats"] = int(silent[p, 2::2].sum())
        row["silent_errors"] = int(silent[p, 3::2].sum())
        row["unreadable_time"] = round(float(beats.unreadable_time[p]), 4)

    truth = np.bincount(beats.y[real], minlength=3) + beats.missed.sum(axis=0)
    result = {
        "split": split,
        "commit": commit,
        "patients": len(beats.subjects),
        "recordings": recordings,
        "detector": {
            "sensitivity": round(float(real.sum() / truth.sum()), 4),
            "precision": round(float(real.mean()), 4),
            "missed": dict(zip("NSV", beats.missed.sum(axis=0).tolist(), strict=True)),
            "missed_marked_unreadable": dict(
                zip("NSV", beats.missed_unreadable.sum(axis=0).tolist(), strict=True)
            ),
        },
        "unreadable_time": round(float(beats.unreadable_time.mean()), 4),
        "network": {
            **report(beats, prob),
            "s_sensitivity": run_sensitivity(beats, prob),
            "v_detail": v_detail(beats, prob),
            "gain_over_baseline_ci": paired_gain(beats, baseline, prob),
        },
        "baseline": {**report(beats, baseline), "s_sensitivity": run_sensitivity(beats, baseline)},
        "policy": {
            "in_use": policy_report(beats, prob, auto),
            "without_gate": policy_report(
                open_gate, prob, policy.decide(prob, fast, open_gate.readable)
            ),
            "without_120_bpm_rule": policy_report(
                beats, prob, policy.decide(prob, never, beats.readable)
            ),
            "no_deferral": policy_report(open_gate, prob, ~never),
        },
        "false_SV_alarms": int((auto & ~real & (prob.argmax(axis=1) > 0)).sum()),
        "by_patient": patients,
    }
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name in ("network", "baseline"):
        show(name, result[name])
        print("  ", result[name]["s_sensitivity"])
    print("gain over baseline", result["network"]["gain_over_baseline_ci"])
    print("V detail", result["network"]["v_detail"], "detector", result["detector"])
    for name, row in result["policy"].items():
        print(f"{name:21}", {k: (v["value"], v["ci"]) for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "predict", "score"])
    parser.add_argument("split", nargs="?", choices=["val", *TAGS], default="val")
    args = parser.parse_args()
    if args.command == "freeze":
        FROZEN.write_text(json.dumps(settings(), indent=1) + "\n", encoding="utf-8")
        print(FROZEN.read_text(encoding="utf-8"))
    else:
        {"predict": predict, "score": score}[args.command](args.split)


if __name__ == "__main__":
    main()

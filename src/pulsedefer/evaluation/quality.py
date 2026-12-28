"""Set the signal-quality limits. Validation patients and test noise are never used.

Training patients with development noise choose how much clean time to give up: the least
of 1%, 2% or 5% that marks at least 90% of the beats missed in muscle and electrode noise at
0 dB. Clean calibration recordings then fix the two limits at that share.
"""

import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pulsedefer.conformal.policy import sustained_fast
from pulsedefer.data.recordings import load, match
from pulsedefer.noise.nstdb import KINDS, add_noise, recording
from pulsedefer.signal.filters import FS, Bandpass
from pulsedefer.signal.quality import SignalQuality
from pulsedefer.signal.rpeak import RPeakDetector
from pulsedefer.signal.stream import AFTER

REPO = Path(__file__).parents[3]
SNRS = (12, 6, 0, -6)
BUDGETS = (0.01, 0.02, 0.05)
FUZZ_SHARE = 0.25  # of the budget; the contrast rule gets the rest


def measure(job: tuple[dict, str | None, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuzz and contrast per second, and the seconds of missed beats and of fast beats."""
    item, kind, snr = job
    x, reference, _, scored = load(item["source"], item["record"], item["channel"])
    if kind is not None:
        noise = recording(kind, "develop")
        offset = zlib.crc32(f"{item['subject']}-{kind}".encode()) % len(noise)
        x = add_noise(x, reference, noise, snr, offset)
    x = Bandpass(0.5, 40)(x)
    quality = SignalQuality()
    quality.push(x)
    detected = np.array([p.r for p in RPeakDetector().push(x)], dtype=int)
    reference = reference[scored[reference]]
    found = [i for i, _ in match(reference, detected[scored[detected]])]
    lost = np.delete(reference, found)
    rr = np.diff(reference) / FS
    is_fast = sustained_fast(rr, np.zeros(len(rr), dtype=int))
    values = np.array([quality.fuzz, quality.contrast])
    return values, *((r + AFTER) // FS - 1 for r in (lost, reference[1:][is_fast]))


def marked(values: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    return (values[0] > limits[0]) | (values[1] < limits[1])


def limits_for(clean: np.ndarray, budget: float) -> tuple[float, float]:
    """Limits that together mark `budget` of clean time, split 1:3 between the rules."""
    low, high = 0.0, 3 * budget
    for _ in range(40):  # the rules overlap, so search for the total
        total = (low + high) / 2
        fuzz = np.quantile(clean[0], 1 - FUZZ_SHARE * total)
        limits = (float(fuzz), float(np.quantile(clean[1], (1 - FUZZ_SHARE) * total)))
        if marked(clean, limits).mean() < budget:
            low = total
        else:
            high = total
    return limits


def main() -> None:
    splits = json.loads((REPO / "manifests" / "splits.json").read_text(encoding="utf-8"))["splits"]
    conditions = [(None, 0)] + [(kind, snr) for kind in KINDS for snr in SNRS]
    train, calib = splits["train"], splits["calib"]
    jobs = [(item, kind, snr) for kind, snr in conditions for item in train]
    jobs += [(item, None, 0) for item in calib]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        parts = list(pool.map(measure, jobs, chunksize=4))

    n = len(train)
    groups = {
        "clean" if kind is None else f"{kind}@{snr}": parts[i * n : (i + 1) * n]
        for i, (kind, snr) in enumerate(conditions)
    }
    clean = np.concatenate([v for v, _, _ in groups["clean"]], axis=1)

    def caught(names: list[str], limits: tuple[float, float]) -> float:
        hits = [marked(v, limits)[lost] for name in names for v, lost, _ in groups[name]]
        return round(float(np.concatenate(hits).mean()), 4)

    training: dict[str, dict] = {}
    for budget in BUDGETS:
        limits = limits_for(clean, budget)
        training[f"{budget:.2f}"] = {
            "missed_marked_at_0_dB": caught(["ma@0", "em@0"], limits),
            "missed_marked": {name: caught([name], limits) for name in groups},
            "clean_fast_beats_marked": round(
                float(np.concatenate([marked(v, limits)[f] for v, _, f in groups["clean"]]).mean()),
                4,
            ),
        }
    enough = [b for b in BUDGETS if training[f"{b:.2f}"]["missed_marked_at_0_dB"] >= 0.9]
    budget = min(enough) if enough else max(BUDGETS)

    calibration = [v for v, _, _ in parts[len(conditions) * n :]]
    fuzz, contrast = limits_for(np.concatenate(calibration, axis=1), budget)
    limits = (round(fuzz, 4), round(contrast, 4))
    share = {
        str(item["subject"]): round(float(marked(v, limits).mean()), 4)
        for item, v in zip(calib, calibration, strict=True)
    }
    report = {
        "clean_time_budget": budget,
        "max_fuzz": limits[0],
        "min_contrast": limits[1],
        "training": training,
        "calibration_time_marked": share,
    }
    path = REPO / "reports" / "quality.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "calibration_time_marked"}))
    print("most marked:", sorted(share.items(), key=lambda kv: -kv[1])[:6])


if __name__ == "__main__":
    main()

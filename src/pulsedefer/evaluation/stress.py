"""Run validation patients through the whole pipeline with real noise added first."""

import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pulsedefer.conformal.policy import MIN_CONFIDENCE, decide, sustained_fast
from pulsedefer.data.beats import Beats, assemble, label_record
from pulsedefer.data.download import data_root
from pulsedefer.data.labels import CLASSES
from pulsedefer.evaluation.metrics import patient_confusion, scores
from pulsedefer.models.resnet1d import BeatNet
from pulsedefer.models.train import predict
from pulsedefer.noise.nstdb import KINDS, add_noise, recording

REPO = Path(__file__).parents[3]
SNRS = (24, 18, 12, 6, 0, -6)


def run_record(job: tuple[dict, str | None, int]) -> dict[str, np.ndarray]:
    item, kind, snr = job
    if kind is None:
        return label_record(item)
    noise = recording(kind)
    # Each patient meets a different, repeatable stretch of noise.
    offset = zlib.crc32(f"{item['subject']}-{kind}".encode()) % len(noise)
    return label_record(item, lambda x, r: add_noise(x, r, noise, snr, offset))


def networks() -> list[BeatNet]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for seed in range(3):
        model = BeatNet(memory=True, typical=True)
        path = data_root() / "models" / f"net_memory_typical_s{seed}.pt"
        model.load_state_dict(torch.load(path, weights_only=True))
        models.append(model.eval().to(device))
    return models


def measure(beats: Beats, prob: np.ndarray, hours: float) -> dict[str, float]:
    pred = prob.argmax(axis=1)
    fast = sustained_fast(beats.rr[:, 0], beats.patient)
    auto = decide(prob, fast, beats.readable)
    ungated = decide(prob, fast, np.ones(len(fast), dtype=bool))
    cm = patient_confusion(beats.y, pred, beats.patient, beats.missed).sum(axis=0)
    real = beats.y >= 0
    total = real.sum() + beats.missed.sum()
    wrong, wrong_ungated = (a & real & (pred != beats.y) for a in (auto, ungated))
    unseen = beats.missed - beats.missed_unreadable
    out = {
        "macro_f1": scores(cm)["f1"].mean(),
        "detector_sensitivity": real.sum() / total,
        "detector_precision": real.mean(),
        "deferred": (~auto).mean(),
        "silent_error": (wrong.sum() + unseen.sum()) / total,
        "silent_error_without_gate": (wrong_ungated.sum() + beats.missed.sum()) / total,
        "deferred_without_gate": (~ungated).mean(),
        "unreadable_time": beats.unreadable_time.mean(),
        "automated_wrong": wrong.sum() / total,
        "missed": beats.missed.sum() / total,
        "missed_unmarked": unseen.sum() / total,
        "false_SV_alarms_per_hour": (auto & ~real & (pred > 0)).sum() / hours,
        "accuracy_when_automated": (auto & (pred == beats.y)).sum() / max(1, auto.sum()),
    }
    for k, c in enumerate(CLASSES):
        own = beats.y == k
        out[f"silent_{c}"] = (wrong[own].sum() + unseen[:, k].sum()) / (
            own.sum() + beats.missed[:, k].sum()
        )
    return {k: round(float(v), 4) for k, v in out.items()}


def main() -> None:
    manifest = json.loads((REPO / "manifests" / "splits.json").read_text(encoding="utf-8"))
    items = manifest["splits"]["val"]
    conditions = [(None, 0)] + [(kind, snr) for kind in KINDS for snr in SNRS]
    jobs = [(item, kind, snr) for kind, snr in conditions for item in items]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        parts = list(pool.map(run_record, jobs))
    models, everyone, results = networks(), np.ones(len(items), dtype=bool), {}
    for i, (kind, snr) in enumerate(conditions):
        beats = assemble(items, parts[i * len(items) : (i + 1) * len(items)])
        prob = np.mean([predict(m, beats, everyone) for m in models], axis=0)
        name = "clean" if kind is None else f"{kind}@{snr}"
        results[name] = measure(beats, prob, hours=0.5 * len(items))
        print(f"{name:7}", results[name], flush=True)
    report = {"patients": len(items), "min_confidence": MIN_CONFIDENCE, "results": results}
    path = REPO / "reports" / "noise_stress.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

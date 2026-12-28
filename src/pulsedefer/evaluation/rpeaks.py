"""Measure R-peak detection on development patients. Locked test data is never read."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pulsedefer.data.labels import CLASSES, target_class
from pulsedefer.data.recordings import load, match
from pulsedefer.signal.filters import FS
from pulsedefer.signal.stream import BeatStream

REPO = Path(__file__).parents[3]


def evaluate(item: dict) -> dict:
    x, reference, symbols, scored = load(item["source"], item["record"], item["channel"])
    beats = BeatStream().push(x)
    detected = np.array([b.r for b in beats])
    symbols = symbols[scored[reference]]
    reference, detected_scored = reference[scored[reference]], detected[scored[detected]]
    pairs = match(reference, detected_scored)
    offsets = [int(detected_scored[j] - reference[i]) for i, j in pairs]
    classes = np.array([target_class(s) or "" for s in symbols])
    found = np.zeros(len(reference), dtype=bool)
    found[[i for i, _ in pairs]] = True
    return {
        "source": item["source"],
        "record": item["record"],
        "tp": len(pairs),
        "fn": len(reference) - len(pairs),
        "fp": len(detected_scored) - len(pairs),
        **{f"{c}_beats": int((classes == c).sum()) for c in CLASSES},
        **{f"{c}_missed": int(((classes == c) & ~found).sum()) for c in CLASSES},
        "offset_ms": round(float(np.median(offsets)) * 1000 / FS, 1),
        "latency_p95_ms": round(
            float(np.percentile([b.ready_at - b.r for b in beats], 95)) * 1000 / FS, 1
        ),
    }


def summarize(rows: list[dict]) -> str:
    tp, fn, fp = (sum(r[k] for r in rows) for k in ("tp", "fn", "fp"))
    return (
        f"sensitivity {tp / (tp + fn):.4f}  precision {tp / (tp + fp):.4f}  beats {tp + fn}  missed "
        + " ".join(
            f"{c} {sum(r[f'{c}_missed'] for r in rows) / max(1, sum(r[f'{c}_beats'] for r in rows)):.2%}"
            for c in CLASSES
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "val"])
    split = parser.parse_args().split
    manifest = json.loads((REPO / "manifests" / "splits.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(evaluate, manifest["splits"][split]))
    with (REPO / "reports" / f"rpeaks_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)
    print(f"{split} all    {summarize(rows)}")
    for source in ("mitdb", "svdb"):
        print(f"{split} {source:6} {summarize([r for r in rows if r['source'] == source])}")
    for r in sorted(rows, key=lambda r: -(r["fn"] + r["fp"]))[:12]:
        print(r)


if __name__ == "__main__":
    main()

"""Build the committed split manifest and class report from the raw annotations."""

import csv
import json
from collections import Counter
from pathlib import Path

import wfdb

from .download import dataset_dir
from .labels import CLASSES, count_targets
from .splits import (
    Record,
    assert_subject_disjoint,
    check_calibration_support,
    load_mitdb_manifest,
    mitdb_subject,
    split_development,
)

REPO = Path(__file__).parents[3]
SIZES = {"train": 60, "val": 9, "calib": 30}
SEED = 0
# SVDB headers do not say which lead ECG1 is.
LEADS = {"mitdb": "MLII", "svdb": "ECG1", "incartdb": "II"}


def symbol_counts(source: str, name: str) -> Counter[str]:
    path = str(dataset_dir(source) / name)
    return Counter(wfdb.read_annotations(path, annotator="atr").symbols)


def channel_index(source: str, name: str) -> int:
    """Find the lead by name; its position varies (record 114 is reversed)."""
    header = wfdb.read_header(str(dataset_dir(source) / name))
    return [s.name for s in header.signals].index(LEADS[source])


def main() -> None:
    mitdb = load_mitdb_manifest(REPO / "manifests" / "mitdb.json")
    svdb = (dataset_dir("svdb") / "RECORDS").read_text(encoding="utf-8").split()
    # SVDB publishes no subject IDs, so each record is assumed to be one subject.
    pool = [("mitdb", n, mitdb_subject(n, mitdb)) for n in mitdb["development"]]
    pool += [("svdb", n, f"svdb-{n}") for n in svdb]

    counts = {(src, name): count_targets(symbol_counts(src, name)) for src, name, _ in pool}
    records = [
        Record(src, name, subj, counts[src, name]["S"] > 0, counts[src, name]["V"] > 0)
        for src, name, subj in pool
    ]
    splits = split_development(records, SIZES, SEED)
    assert_subject_disjoint(
        {k: [r.subject for r in v] for k, v in splits.items()}
        | {"locked_test": [mitdb_subject(n, mitdb) for n in mitdb["locked_test"]]}
    )
    check_calibration_support(splits["calib"])

    manifest = {
        "seed": SEED,
        "svdb_subjects": "assumed one per record; the database publishes no subject IDs",
        "splits": {
            split: [
                {
                    "source": r.source,
                    "record": r.name,
                    "subject": r.subject,
                    "channel": channel_index(r.source, r.name),
                }
                for r in sorted(recs, key=lambda r: r.subject)
            ]
            for split, recs in splits.items()
        },
    }
    (REPO / "manifests" / "splits.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    report = REPO / "reports" / "class_counts.csv"
    report.parent.mkdir(exist_ok=True)
    with report.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["split", "source", "record", *CLASSES])
        for split, recs in splits.items():
            for r in sorted(recs, key=lambda r: r.subject):
                out.writerow(
                    [split, r.source, r.name, *(counts[r.source, r.name][c] for c in CLASSES)]
                )

    for split, recs in splits.items():
        for cls in CLASSES:
            per = sorted((counts[r.source, r.name][cls] for r in recs), reverse=True)
            total = sum(per)
            print(
                f"{split:5} {cls}: {total:6} beats, {sum(n > 0 for n in per):2}/{len(per)} subjects, "
                f"{sum(n >= 10 for n in per):2} with 10+, largest {per[0] / total:.0%}"
            )


if __name__ == "__main__":
    main()

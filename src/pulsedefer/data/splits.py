"""Subject-disjoint splits. A subject, not a record, is the unit of assignment."""

import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Record:
    source: str
    name: str
    subject: str
    has_s: bool
    has_v: bool


def load_mitdb_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mitdb_subject(name: str, manifest: Mapping) -> str:
    for subject, records in manifest["shared_subjects"].items():
        if name in records:
            return subject
    return f"mitdb-{name}"


def assert_subject_disjoint(splits: Mapping[str, Iterable[str]]) -> None:
    """Raise ValueError if any subject appears in more than one split."""
    seen: dict[str, str] = {}
    for split, subjects in splits.items():
        for subject in set(subjects):
            if subject in seen:
                raise ValueError(f"{subject} is in both {seen[subject]} and {split}")
            seen[subject] = split


def split_development(
    records: Iterable[Record], sizes: Mapping[str, int], seed: int
) -> dict[str, list[Record]]:
    """Split subjects into the given sizes, balancing source and S/V presence.

    Sizes count subjects and must sum to the number of distinct subjects.
    """
    by_subject: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_subject[record.subject].append(record)
    n = len(by_subject)
    if sum(sizes.values()) != n:
        raise ValueError(f"sizes sum to {sum(sizes.values())}, but there are {n} subjects")

    strata: dict[tuple, list[str]] = defaultdict(list)
    for subject, recs in by_subject.items():
        sources = tuple(sorted({r.source for r in recs}))
        strata[(sources, any(r.has_s for r in recs), any(r.has_v for r in recs))].append(subject)

    rng = random.Random(seed)
    ordered: list[str] = []
    for key in sorted(strata):
        subjects = sorted(strata[key])
        rng.shuffle(subjects)
        ordered += subjects

    # Give each subject to the split furthest behind its target share, so every
    # stratum is spread proportionally and the final sizes are exact.
    assigned = dict.fromkeys(sizes, 0)
    out: dict[str, list[Record]] = {name: [] for name in sizes}
    for i, subject in enumerate(ordered, start=1):
        name = max(sizes, key=lambda s: sizes[s] * i / n - assigned[s])
        assigned[name] += 1
        out[name] += by_subject[subject]
    return out


def check_calibration_support(records: Iterable[Record], minimum: int = 9) -> None:
    """Require enough distinct subjects with S and with V beats (9 for alpha=0.10)."""
    records = list(records)
    for cls, attr in (("S", "has_s"), ("V", "has_v")):
        n = len({r.subject for r in records if getattr(r, attr)})
        if n < minimum:
            raise ValueError(f"only {n} calibration subjects have {cls} beats; need {minimum}")

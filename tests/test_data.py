import csv
from collections import Counter
from pathlib import Path

import pytest

from pulsedefer.data.labels import aami_class, count_targets, target_class
from pulsedefer.data.splits import (
    Record,
    assert_subject_disjoint,
    check_calibration_support,
    load_mitdb_manifest,
    mitdb_subject,
    split_development,
)

MANIFESTS = Path(__file__).parents[1] / "manifests"
MANIFEST = load_mitdb_manifest(MANIFESTS / "mitdb.json")
with (MANIFESTS / "mitdb_expected_counts.csv").open(encoding="utf-8") as f:
    COUNTS = {r.pop("record"): {k: int(v) for k, v in r.items()} for r in csv.DictReader(f)}


def subjects(names):
    return [mitdb_subject(n, MANIFEST) for n in names]


def aami_totals(names):
    total = Counter()
    for name in names:
        for symbol, n in COUNTS[name].items():
            total[aami_class(symbol)] += n
    return total


def pool():
    return [Record("a", f"a{i}", f"a{i}", i % 2 == 0, i % 3 == 0) for i in range(21)] + [
        Record("b", f"b{i}", f"b{i}", i % 4 != 0, i % 2 == 0) for i in range(78)
    ]


SIZES = {"train": 60, "val": 9, "calib": 30}


def test_label_mapping():
    assert target_class("F") == "V"
    assert target_class("Q") is None
    assert target_class("+") is None
    assert count_targets(["N", "B", "A", "V", "F", "Q", "~"]) == {"N": 2, "S": 1, "V": 2}


def test_manifest_covers_every_record_once():
    names = MANIFEST["development"] + MANIFEST["locked_test"] + list(MANIFEST["excluded"])
    assert len(names) == 48
    assert set(names) == set(COUNTS)


def test_reference_totals_match_published_split():
    ds1 = aami_totals(MANIFEST["development"] + ["201"])
    ds2 = aami_totals(MANIFEST["locked_test"])
    assert (ds1["S"], ds1["F"], ds1["Q"]) == (944, 415, 8)
    assert (ds2["S"], ds2["F"]) == (1837, 388)


def test_development_and_locked_test_are_subject_disjoint():
    assert_subject_disjoint(
        {"dev": subjects(MANIFEST["development"]), "test": subjects(MANIFEST["locked_test"])}
    )


def test_original_ds1_ds2_split_is_caught_as_leaky():
    with pytest.raises(ValueError, match="mitdb-201-202"):
        assert_subject_disjoint(
            {
                "ds1": subjects(MANIFEST["development"] + ["201"]),
                "ds2": subjects(MANIFEST["locked_test"]),
            }
        )


@pytest.mark.parametrize("seed", range(20))
def test_split_is_exact_disjoint_and_balanced(seed):
    splits = split_development(pool(), SIZES, seed)
    assert {k: len(v) for k, v in splits.items()} == SIZES
    assert_subject_disjoint({k: [r.subject for r in v] for k, v in splits.items()})
    assert 5 <= sum(r.source == "a" for r in splits["calib"]) <= 8
    check_calibration_support(splits["calib"])


def test_split_ignores_input_order_and_depends_on_seed():
    first = split_development(pool(), SIZES, 0)
    assert first == split_development(reversed(pool()), SIZES, 0)
    assert first != split_development(pool(), SIZES, 1)


def test_multi_record_subject_stays_together():
    records = [Record("a", f"r{i}", f"p{i // 2}", True, True) for i in range(20)]
    splits = split_development(records, {"train": 6, "calib": 4}, 0)
    assert [len(v) for v in splits.values()] == [12, 8]
    assert_subject_disjoint({k: [r.subject for r in v] for k, v in splits.items()})


def test_bad_sizes_and_thin_calibration_are_rejected():
    with pytest.raises(ValueError, match="sizes sum"):
        split_development(pool(), {"train": 1}, 0)
    with pytest.raises(ValueError, match="S beats"):
        check_calibration_support([Record("a", "r", "p", False, True)] * 20)

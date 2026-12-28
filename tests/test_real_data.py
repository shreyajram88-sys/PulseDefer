import json

import pytest
from test_data import COUNTS, MANIFEST, MANIFESTS, subjects

from pulsedefer.data.download import dataset_dir, verify
from pulsedefer.data.splits import assert_subject_disjoint

needs_data = pytest.mark.skipif(
    not (dataset_dir("mitdb").exists() and dataset_dir("svdb").exists()),
    reason="datasets not downloaded",
)


def test_committed_splits_are_complete_and_subject_disjoint():
    splits = json.loads((MANIFESTS / "splits.json").read_text(encoding="utf-8"))["splits"]
    assert {k: len(v) for k, v in splits.items()} == {"train": 60, "val": 9, "calib": 30}
    names = {k: [r["subject"] for r in v] for k, v in splits.items()}
    assert_subject_disjoint(names | {"locked": subjects(MANIFEST["locked_test"])})
    mitdb = [r["record"] for v in splits.values() for r in v if r["source"] == "mitdb"]
    assert sorted(mitdb) == sorted(MANIFEST["development"])


@needs_data
@pytest.mark.parametrize("source", ["mitdb", "svdb"])
def test_files_match_published_checksums(source):
    verify(dataset_dir(source))


@needs_data
@pytest.mark.parametrize("record", sorted(COUNTS))
def test_annotations_match_published_counts(record):
    from pulsedefer.data.build import symbol_counts

    actual = symbol_counts("mitdb", record)
    assert {s: actual[s] for s in COUNTS[record]} == COUNTS[record]


@needs_data
def test_lead_is_selected_by_name():
    from pulsedefer.data.build import channel_index

    assert channel_index("mitdb", "114") == 1
    assert channel_index("mitdb", "101") == 0


def test_verify_detects_altered_file(tmp_path):
    (tmp_path / "a.dat").write_bytes(b"changed")
    (tmp_path / "SHA256SUMS.txt").write_text("0" * 64 + " a.dat\n")
    with pytest.raises(ValueError, match="a.dat"):
        verify(tmp_path)

import numpy as np
import pytest

from pulsedefer.data.beats import beats_path, load_beats
from pulsedefer.evaluation.metrics import patient_confusion, scores, summarize


def small_case():
    y = np.array([0, 0, 1, 2, -1, 0])
    pred = np.array([0, 1, 1, 2, 2, 0])
    patient = np.array([0, 0, 0, 1, 1, 1])
    missed = np.array([[0, 1, 0], [0, 0, 3]])
    return patient_confusion(y, pred, patient, missed)


def test_missed_beats_and_false_detections_count_as_errors():
    s = scores(small_case().sum(axis=0))
    np.testing.assert_allclose(s["sensitivity"], [2 / 3, 1 / 2, 1 / 4])
    np.testing.assert_allclose(s["precision"], [1, 1 / 2, 1 / 2])


def test_patient_average_ignores_patients_with_few_beats():
    cm = np.zeros((3, 4, 4), dtype=int)
    cm[0, 1, 1], cm[1, 1, 0], cm[2, 1, 0] = 1000, 10, 9
    s = summarize(cm, resamples=200)["classes"]["S"]
    assert s["patient_mean_sensitivity"] == 0.5
    assert s["sensitivity"] > 0.98
    assert s["sensitivity_ci"][0] < 0.5


def test_f1_matches_sklearn_when_detection_is_perfect():
    f1_score = pytest.importorskip("sklearn.metrics").f1_score
    rng = np.random.default_rng(0)
    y, pred, patient = rng.integers(3, size=(3, 500))
    cm = patient_confusion(y, pred, patient, np.zeros((3, 3), dtype=int))
    expected = f1_score(y, pred, average=None)
    np.testing.assert_allclose(scores(cm.sum(axis=0))["f1"], expected)


def test_folds_never_share_a_patient():
    pytest.importorskip("sklearn")
    if not beats_path("train").exists():
        pytest.skip("beats not built")
    from pulsedefer.models.baseline import fold_indices

    beats = load_beats("train")
    folds = fold_indices(beats)
    for train, test in folds:
        assert not set(beats.patient[train]) & set(beats.patient[test])
    assert sorted(np.concatenate([t for _, t in folds])) == list(range(len(beats.y)))


@pytest.mark.parametrize("split", ["train", "val", "calib"])
def test_built_beats_agree_with_annotations(split):
    if not beats_path(split).exists():
        pytest.skip("beats not built")
    import csv

    from test_data import MANIFESTS

    beats = load_beats(split)
    with (MANIFESTS.parent / "reports" / "class_counts.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    for k, c in enumerate("NSV"):
        built = int((beats.y == k).sum()) + int(beats.missed[:, k].sum())
        annotated = sum(int(r[c]) for r in rows)
        # Only the unscored seconds at each end and ventricular flutter differ.
        assert 0 <= annotated - built <= 10 * len(rows)
    assert np.isfinite(beats.window).all() and np.isfinite(beats.rr).all()

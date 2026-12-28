import numpy as np

from pulsedefer.conformal.lac import calibrate, prediction_sets, weighted_threshold
from pulsedefer.conformal.policy import automated, sustained_fast


def test_needs_nine_patients_for_ninety_percent():
    for patients, finite in ((8, False), (9, True)):
        p = np.repeat(np.arange(patients), 1000)
        q = weighted_threshold(np.random.default_rng(0).random(len(p)), p, 0.10)
        assert np.isfinite(q) == finite


def test_one_long_recording_does_not_dominate():
    patient = np.r_[np.zeros(100_000, int), np.repeat(np.arange(1, 30), 10)]
    score = np.where(patient == 0, 0.9, 0.1)
    assert weighted_threshold(score, patient, 0.10) == 0.1


def test_coverage_holds_for_new_patients_with_correlated_beats():
    rng = np.random.default_rng(0)
    covered = []
    for _ in range(1500):
        shift = rng.normal(0, 1, 31)  # each patient has their own difficulty
        sizes = rng.integers(1, 200, 30)
        patient = np.repeat(np.arange(30), sizes)
        q = weighted_threshold(shift[patient] + rng.normal(0, 0.3, len(patient)), patient, 0.10)
        covered.append(shift[30] + rng.normal(0, 0.3) <= q)
    assert 0.88 <= np.mean(covered) <= 0.97


def test_missing_class_is_never_ruled_out():
    prob = np.tile([0.98, 0.01, 0.01], (90, 1))
    q = calibrate(prob, np.zeros(90, int), np.repeat(np.arange(9), 10))
    assert np.isinf(q[1:]).all()
    assert prediction_sets(prob, q).all()


def test_a_set_holding_only_an_unlikely_class_is_deferred():
    prob = np.array([[0.96, 0.03, 0.01], [0.99, 0.005, 0.005], [0.01, 0.01, 0.98]])
    sets = prediction_sets(prob, 1 - np.array([0.97, 0.14, 0.008]))
    assert sets[0].tolist() == [False, False, True]
    assert automated(prob, sets).tolist() == [False, True, True]


def test_fast_rhythm_blocks_only_normal_calls():
    prob = np.array([[0.99, 0.005, 0.005], [0.01, 0.98, 0.01]])
    sets = prob > 0.9
    assert automated(prob, sets, np.array([True, True])).tolist() == [False, True]


def test_sustained_fast_needs_a_full_run_in_one_patient():
    rr = np.r_[np.full(10, 0.4), np.full(10, 0.8), np.full(5, 0.4)]
    fast = sustained_fast(rr, np.r_[np.zeros(20, int), np.ones(5, int)], 120)
    assert not fast[:7].any() and fast[7:10].all()
    assert not fast[14:].any()

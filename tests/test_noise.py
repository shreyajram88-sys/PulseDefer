import json

import numpy as np
import pytest
from test_data import MANIFESTS
from test_signal import synthetic_ecg

from pulsedefer.conformal.policy import MIN_CONFIDENCE, decide
from pulsedefer.data.download import dataset_dir
from pulsedefer.noise.nstdb import add_noise, noise_power, signal_power


@pytest.mark.parametrize("snr", [24, 0, -6])
def test_added_noise_has_the_requested_snr(snr):
    x, r = synthetic_ecg(120)
    noise = np.random.default_rng(0).normal(0, 7, 200 * 360)
    added = add_noise(x, r, noise, snr, 1234) - x
    measured = 10 * np.log10(signal_power(x, r) / noise_power(added))
    assert abs(measured - snr) < 0.1


def test_signal_power_uses_qrs_height():
    x = np.zeros(3600)
    r = np.arange(200, 3400, 200)
    x[r] = 2.0
    assert signal_power(x, r) == pytest.approx(0.5)


def test_short_noise_repeats_without_a_jump():
    ramp = np.linspace(0, 1, 1000)
    x, r = synthetic_ecg(20)
    added = add_noise(x, r, ramp + np.sin(np.arange(1000) / 20), 0, 900) - x
    assert np.abs(np.diff(added)).max() < 0.2 * np.ptp(added)


def test_policy_defers_unsure_beats_and_fast_normals():
    prob = np.array([[0.999, 0.001, 0], [0.999, 0.001, 0], [0.001, 0.999, 0], [0.9, 0.1, 0]])
    fast = np.array([False, True, True, False])
    assert decide(prob, fast, np.ones(4, dtype=bool)).tolist() == [True, False, True, False]


def test_policy_cutoff_is_the_one_chosen_on_calibration():
    report = json.loads((MANIFESTS.parent / "reports" / "deferral.json").read_text())
    row = report["table"][f"{report['policy_in_use']}@0.20"]
    assert MIN_CONFIDENCE == row["setting"]
    assert row["calib"]["deferred"] <= 0.20


@pytest.mark.skipif(not dataset_dir("nstdb").exists(), reason="NSTDB not downloaded")
def test_stress_noise_never_uses_the_half_reserved_for_training():
    import wfdb

    from pulsedefer.noise.nstdb import KINDS, recording

    for kind in KINDS:
        rec = wfdb.read_record(str(dataset_dir("nstdb") / kind), layout="uniform", channels=[0])
        np.testing.assert_array_equal(recording(kind), rec.signals.values[325000:, 0])
        np.testing.assert_array_equal(recording(kind, "develop"), rec.signals.values[:325000, 0])

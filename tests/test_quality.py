import json

import numpy as np
import pytest
from test_data import MANIFESTS
from test_signal import run, synthetic_ecg

from pulsedefer.conformal.policy import decide
from pulsedefer.signal.filters import FS
from pulsedefer.signal.quality import MAX_FUZZ, MIN_CONTRAST
from pulsedefer.signal.stream import AFTER, BeatStream


def verdicts(x, chunk=None):
    stream = BeatStream()
    for i in range(0, len(x), chunk or len(x)):
        stream.push(x[i : i + (chunk or len(x))])
    return stream.quality.readable


def noisy_middle(low, high, amplitude):
    """Clean signal with band-limited noise between seconds 20 and 40."""
    x, _ = synthetic_ecg(90)
    spectrum = np.fft.rfft(np.random.default_rng(3).normal(size=len(x)))
    hz = np.fft.rfftfreq(len(x), 1 / FS)
    noise = np.fft.irfft(np.where((hz > low) & (hz < high), spectrum, 0), len(x))
    middle = slice(20 * FS, 40 * FS)
    x[middle] += amplitude * noise[middle] / noise.std()
    return x


def test_clean_signal_is_readable():
    assert verdicts(synthetic_ecg()[0]).all()


@pytest.mark.parametrize("low, high", [(20, 40), (2, 15)], ids=["muscle", "movement"])
def test_noise_is_marked_and_the_gate_reopens(low, high):
    readable = verdicts(noisy_middle(low, high, 1.0))
    assert readable[:20].all()
    # Movement must fill most of the 10-second window before the gate closes.
    assert not readable[28:40].any()
    assert readable[52:].all()  # 10 seconds of history, plus the filters settling


def test_flat_lead_is_unreadable_even_after_good_beats():
    x, _ = synthetic_ecg(60, noise=0)
    x[30 * FS :] = x[30 * FS]
    readable = verdicts(x)
    assert readable[5:30].all()
    assert not readable[36:].any()


@pytest.mark.parametrize("chunk", [1, 37, 5000])
def test_verdicts_do_not_depend_on_chunk_size(chunk):
    x = noisy_middle(20, 40, 0.5)[: 45 * FS]
    np.testing.assert_array_equal(verdicts(x, chunk), verdicts(x))


def test_future_noise_cannot_change_past_verdicts():
    clean = synthetic_ecg(90)[0]
    np.testing.assert_array_equal(
        verdicts(noisy_middle(20, 40, 5.0))[:20], verdicts(clean[: 20 * FS])
    )


def test_beats_carry_the_latest_verdict_without_extra_delay():
    x = noisy_middle(2, 15, 1.0)
    readable = verdicts(x)
    beats = run(x, [36])
    assert {b.readable for b in beats} == {True, False}
    for b in beats:
        assert b.readable == readable[(b.r + AFTER) // FS - 1]
        assert b.ready_at >= b.r + AFTER


def test_unreadable_beats_are_never_automated():
    prob = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    fast = np.zeros(2, dtype=bool)
    assert decide(prob, fast, np.array([True, False])).tolist() == [True, False]


def test_limits_are_the_ones_set_on_calibration():
    report = json.loads((MANIFESTS.parent / "reports" / "quality.json").read_text())
    assert (report["max_fuzz"], report["min_contrast"]) == (MAX_FUZZ, MIN_CONTRAST)
    chosen = report["training"][f"{report['clean_time_budget']:.2f}"]
    assert chosen["missed_marked_at_0_dB"] >= 0.9

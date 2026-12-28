import json

import numpy as np
import pytest
from test_real_data import MANIFESTS, needs_data

from pulsedefer.data.recordings import load, match
from pulsedefer.evaluation.rpeaks import evaluate
from pulsedefer.signal.features import RRFeatures, TypicalBeat
from pulsedefer.signal.filters import FS, Bandpass, to_model_rate
from pulsedefer.signal.stream import BEFORE, WINDOW, BeatStream


def synthetic_ecg(seconds=60, seed=0, noise=0.02):
    """P-QRS-T shapes at irregular intervals; returns the signal and true R positions."""
    rng = np.random.default_rng(seed)
    r = np.cumsum(rng.uniform(0.6, 1.1, int(seconds / 0.6)))
    r = r[(r > 0.5) & (r < seconds - 1)]
    t = np.arange(seconds * FS) / FS
    x = 0.3 * np.sin(2 * np.pi * 0.2 * t) + rng.normal(0, noise, len(t)) + 1.5
    for beat in r:
        for amp, at, width in ((0.12, -0.17, 0.025), (1.1, 0, 0.012), (0.25, 0.25, 0.05)):
            x += amp * np.exp(-0.5 * ((t - beat - at) / width) ** 2)
    return x, np.round(r * FS).astype(int)


def run(x, chunk_sizes):
    stream, out, i, k = BeatStream(), [], 0, 0
    while i < len(x):
        n = chunk_sizes[k % len(chunk_sizes)]
        out += stream.push(x[i : i + n])
        i, k = i + n, k + 1
    return out


def assert_same(a, b):
    assert [(p.r, p.ready_at) for p in a] == [(p.r, p.ready_at) for p in b]
    np.testing.assert_allclose([p.window for p in a], [p.window for p in b], atol=1e-6)
    np.testing.assert_allclose([p.typical for p in a], [p.typical for p in b], atol=1e-6)
    np.testing.assert_allclose([p.rr for p in a], [p.rr for p in b], atol=1e-6)
    assert [p.readable for p in a] == [p.readable for p in b]


@pytest.mark.parametrize("chunks", [[1], [36], [7, 501, 90], [5000]])
def test_output_does_not_depend_on_chunk_size(chunks):
    x, _ = synthetic_ecg()
    assert_same(run(x, chunks), BeatStream().push(x))


def test_ready_at_is_the_exact_sample_each_beat_appears():
    x, _ = synthetic_ecg(20)
    stream = BeatStream()
    for n, sample in enumerate(x, start=1):
        for beat in stream.push(np.array([sample])):
            assert beat.ready_at == n


def test_future_samples_cannot_change_past_beats():
    x, _ = synthetic_ecg()
    cut = 30 * FS
    changed = x.copy()
    changed[cut:] = np.random.default_rng(1).normal(0, 5, len(x) - cut)
    a, b = ([p for p in BeatStream().push(s) if p.ready_at <= cut] for s in (x, changed))
    assert len(a) > 20
    assert_same(a, b)


def test_finds_every_synthetic_beat_with_centered_windows():
    x, truth = synthetic_ecg()
    beats = BeatStream().push(x)
    truth = truth[truth >= beats[0].r - 10]
    assert len(match(truth, np.array([b.r for b in beats]))) == len(truth) == len(beats)
    for beat in beats:
        assert beat.window.shape == (WINDOW,)
        assert abs(int(np.argmax(np.abs(beat.window))) - BEFORE) <= 3


def test_amplitude_and_offset_do_not_change_model_input():
    x, _ = synthetic_ecg()
    a, b = BeatStream().push(x), BeatStream().push(3 * x + 10)
    np.testing.assert_allclose([p.window for p in a], [p.window for p in b], atol=1e-4)


def test_recovers_after_a_large_artifact():
    x, truth = synthetic_ecg()
    x[20 * FS : 21 * FS] += np.random.default_rng(2).normal(0, 20, FS)
    late = truth[truth > 32 * FS]
    found = np.array([b.r for b in BeatStream().push(x)])
    assert len(match(late, found[found > 31 * FS])) == len(late)


def test_flat_signal_gives_no_beats_and_bad_input_is_rejected():
    assert BeatStream().push(np.full(30 * FS, 2.0)) == []
    assert BeatStream().push(np.empty(0)) == []
    with pytest.raises(ValueError, match="NaN"):
        BeatStream().push(np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="1D"):
        BeatStream().push(np.zeros((2, 2)))


def test_rr_features_use_past_beats():
    f = RRFeatures()
    assert f.push(0) is None
    np.testing.assert_allclose(f.push(360), [1, 1, 1, 1])
    np.testing.assert_allclose(f.push(540), [0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(f.push(900), [1, 1 / 0.75, 2, 1 / 0.875], rtol=1e-6)


def test_long_fast_run_still_looks_fast_against_resting_rhythm():
    f, r = RRFeatures(), 0
    for rr in [360] * 60 + [180] * 40:
        r += rr
        last = f.push(r)
    _, recent, _, resting = last
    assert recent == 1  # the short reference has adapted to the run
    assert resting == 0.5


def test_bandpass_starts_without_a_step():
    assert np.abs(Bandpass(0.5, 40)(np.full(1000, 5.0))).max() < 1e-9


def test_resampling_keeps_time_and_shape():
    t = np.arange(1280) / 128
    y = to_model_rate(np.sin(2 * np.pi * 5 * t), 128)
    assert len(y) == 3600
    expected = np.sin(2 * np.pi * 5 * np.arange(3600) / 360)
    np.testing.assert_allclose(y[360:-360], expected[360:-360], atol=0.01)


def test_match_is_one_to_one():
    assert match(np.array([100, 500]), np.array([90, 102, 700])) == [(0, 1)]


@needs_data
@pytest.mark.parametrize("record", ["208", "800"])
def test_real_record_streams_like_batch_and_is_detected(record):
    splits = json.loads((MANIFESTS / "splits.json").read_text(encoding="utf-8"))["splits"]
    item = next(r for v in splits.values() for r in v if r["record"] == record)
    x = load(item["source"], item["record"], item["channel"])[0][: 300 * FS]
    assert_same(run(x, [36]), BeatStream().push(x))
    row = evaluate(item)
    assert row["tp"] / (row["tp"] + row["fn"]) > 0.98
    assert row["tp"] / (row["tp"] + row["fp"]) > 0.98


def test_typical_beat_is_past_only_and_ignores_odd_beats():
    t = TypicalBeat(history=5)
    normal, odd = np.zeros(306, np.float32), np.full(306, 9, np.float32)
    np.testing.assert_array_equal(t.push(normal), normal)
    for w in (normal, normal, odd):
        t.push(w)
    np.testing.assert_array_equal(t.push(odd), normal)

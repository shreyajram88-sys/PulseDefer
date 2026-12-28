import json

import numpy as np
import pytest
from test_data import MANIFESTS

torch = pytest.importorskip("torch")

from pulsedefer.data.beats import Beats
from pulsedefer.models.resnet1d import BeatNet
from pulsedefer.models.train import LENGTH, fit, predict, sequences


def inputs(beats=40):
    rng = torch.Generator().manual_seed(0)
    return torch.randn(1, beats, 2, 306, generator=rng), 0.5 + torch.rand(
        1, beats, 4, generator=rng
    )


@pytest.mark.parametrize("memory", [False, True])
def test_later_beats_cannot_change_earlier_predictions(memory):
    model, (w, rr) = BeatNet(memory, typical=True).eval(), inputs()
    w2, rr2 = w.clone(), rr.clone()
    w2[:, 20:], rr2[:, 20:] = 9.0, 3.0
    with torch.no_grad():
        a, b = model(w, rr)[0], model(w2, rr2)[0]
    torch.testing.assert_close(a[:, :20], b[:, :20])
    assert not torch.allclose(a[:, 20:], b[:, 20:])


def test_beat_by_beat_with_state_matches_whole_recording():
    model, (w, rr) = BeatNet(True, typical=True).eval(), inputs()
    state, out = None, []
    with torch.no_grad():
        for i in range(w.shape[1]):
            logits, state = model(w[:, i : i + 1], rr[:, i : i + 1], state)
            out.append(logits)
        whole = model(w, rr)[0]
    torch.testing.assert_close(torch.cat(out, 1), whole, atol=1e-5, rtol=1e-4)


def test_sequences_never_cross_patients():
    patient = np.repeat([0, 1, 2], [1000, 300, 130])
    for start in sequences(patient, np.random.default_rng(0)):
        assert len(set(patient[start : start + LENGTH])) == 1
        assert start + LENGTH <= len(patient)


def test_training_learns_an_easy_pattern_on_cpu():
    rng = np.random.default_rng(0)
    y = rng.integers(3, size=4 * 512).astype(np.int8)
    window = rng.normal(0, 0.1, (len(y), 306)).astype(np.float32)
    window[np.arange(len(y)), 60 + 60 * y.astype(int)] += 8
    beats = Beats(
        window,
        np.zeros_like(window),
        np.ones((len(y), 4), np.float32),
        y,
        np.zeros(len(y), bool),
        np.repeat(np.arange(4), 512),
        np.array(list("abcd")),
        np.zeros((4, 3), int),
        np.ones(len(y), bool),
        np.zeros((4, 3), int),
        np.zeros(4),
    )
    train = np.array([True, True, True, False])
    model = fit(beats, train, True, True, 0, epochs=20, device="cpu")
    prob = predict(model, beats, ~train)
    held_out = beats.patient == 3
    assert np.isnan(prob[~held_out]).all()
    assert (prob[held_out].argmax(1) == y[held_out]).mean() > 0.9


def test_saved_folds_cover_training_patients():
    folds = json.loads((MANIFESTS / "folds.json").read_text())
    splits = json.loads((MANIFESTS / "splits.json").read_text())["splits"]
    assert set(folds) == {r["subject"] for r in splits["train"]}
    assert set(folds.values()) == set(range(5))

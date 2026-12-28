import json

import numpy as np
import pytest
from test_data import MANIFESTS

from pulsedefer.data.beats import Beats
from pulsedefer.data.download import data_root
from pulsedefer.evaluation import final

FROZEN = MANIFESTS / "frozen.json"
needs_models = pytest.mark.skipif(
    not (data_root() / "models" / "baseline.joblib").exists(), reason="models not trained"
)


@needs_models
@pytest.mark.skipif(not FROZEN.exists(), reason="not frozen yet")
def test_settings_and_models_still_match_the_freeze():
    assert final.settings() == json.loads(FROZEN.read_text(encoding="utf-8"))


@needs_models
def test_changed_settings_block_the_locked_test(monkeypatch, tmp_path):
    frozen = final.settings()
    frozen["policy"]["min_confidence"] = 0.5
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen))
    monkeypatch.setattr(final, "FROZEN", path)
    with pytest.raises(SystemExit, match="differ"):
        final.check_frozen("ds2")


@needs_models
def test_locked_test_cannot_run_twice(monkeypatch, tmp_path):
    done = tmp_path / "done"
    done.touch()
    monkeypatch.setattr(final, "check_frozen", lambda split: "commit")
    monkeypatch.setattr(final, "report_path", lambda split: done)
    for step in (final.predict, final.score):
        for split in final.TAGS:
            with pytest.raises(SystemExit, match="one-time"):
                step(split)


def test_recordings_of_one_person_are_joined():
    beats = Beats(
        *(np.zeros((4, 1)),) * 3,
        y=np.array([0, 1, 2, 0]),
        fusion=np.zeros(4, bool),
        patient=np.array([0, 1, 1, 2]),
        subjects=np.array(["b", "a", "b"]),
        missed=np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3]]),
        readable=np.ones(4, bool),
        missed_unreadable=np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]]),
        unreadable_time=np.array([0.2, 0.5, 0.4]),
    )
    joined = final.by_subject(beats)
    assert joined.subjects.tolist() == ["a", "b"]
    assert joined.patient.tolist() == [1, 0, 0, 1]
    assert joined.missed.tolist() == [[0, 2, 0], [1, 0, 3]]
    assert joined.missed_unreadable.tolist() == [[0, 0, 0], [1, 0, 1]]
    np.testing.assert_allclose(joined.unreadable_time, [0.5, 0.3])


def test_incart_manifest_covers_every_recording_once():
    patients = json.loads((MANIFESTS / "incart.json").read_text(encoding="utf-8"))["patients"]
    assert len(patients) == 32
    assert sorted(r for records in patients.values() for r in records) == [
        f"I{i:02d}" for i in range(1, 76)
    ]

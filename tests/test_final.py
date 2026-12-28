import json

import pytest
from test_data import MANIFESTS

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
        final.check_frozen()


@needs_models
def test_locked_test_cannot_run_twice(monkeypatch, tmp_path):
    done = tmp_path / "done"
    done.touch()
    monkeypatch.setattr(final, "check_frozen", lambda: "commit")
    monkeypatch.setattr(final, "report_path", lambda split: done)
    for step in (final.predict, final.score):
        with pytest.raises(SystemExit, match="one-time"):
            step("ds2")

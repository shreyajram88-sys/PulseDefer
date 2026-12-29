import json
import subprocess
import sys

import numpy as np
import pytest
from test_data import MANIFESTS

pytest.importorskip("onnxruntime")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from test_signal import synthetic_ecg

from pulsedefer.conformal import policy
from pulsedefer.serving import api
from pulsedefer.serving.engine import MODEL, LiveSession, Network
from pulsedefer.signal import quality
from pulsedefer.signal.filters import FS
from pulsedefer.signal.rpeak import RPeakDetector

GOLDEN = MANIFESTS.parent / "tests" / "golden_serving.json"


@pytest.fixture(scope="module")
def network():
    return Network()


@pytest.fixture
def client():
    with TestClient(api.app) as c:
        yield c


class FakeNetwork:
    """Always returns the same probabilities and counts the beats it is given."""

    start = np.zeros((3, 128), np.float32)

    def __init__(self, *prob):
        self.prob, self.beats = np.array([prob], np.float32), 0

    def __call__(self, window, rr, state):
        self.beats += 1
        return self.prob, state


def run(network, x, size=36):
    session = LiveSession(network)
    return [e for i in range(0, len(x), size) for e in session.push(x[i : i + size])]


def beats(events):
    return [e for e in events if e["type"] == "beat"]


def steady(bpm, seconds=40):
    t = np.arange(seconds * FS) / FS
    x = np.random.default_rng(0).normal(0, 0.005, len(t))
    for r in np.arange(0.5, seconds, 60 / bpm):
        x += np.exp(-0.5 * ((t - r) / 0.012) ** 2)
    return x


def test_service_uses_the_frozen_settings_and_models(network):
    frozen = json.loads((MANIFESTS / "frozen.json").read_text(encoding="utf-8"))
    assert frozen["policy"] == {
        "min_confidence": policy.MIN_CONFIDENCE,
        "fast_bpm": policy.FAST_BPM,
        "fast_run_beats": policy.RUN,
    }
    assert frozen["quality_gate"] == {
        "seconds": quality.SECONDS,
        "quiet_quantile": quality.QUIET,
        "max_fuzz": quality.MAX_FUZZ,
        "min_contrast": quality.MIN_CONTRAST,
    }
    assert frozen["detector"] == {
        "threshold": RPeakDetector.THRESHOLD,
        "t_slope": RPeakDetector.T_SLOPE,
    }
    networks = {k: v for k, v in frozen["models_sha256"].items() if k.endswith(".pt")}
    assert network.sources == networks


def test_model_file_holds_no_folder_names():
    content = MODEL.read_bytes().lower()
    for word in (b"c:\\", b"users", b"/home/", b"stack_trace", b".py"):
        assert word not in content


def test_export_matches_pytorch_beat_by_beat(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    from pulsedefer.models.resnet1d import BeatNet
    from pulsedefer.serving.export import export, largest_difference

    torch.manual_seed(0)
    models = [BeatNet(memory=True, typical=True).eval() for _ in range(3)]
    export(models, tmp_path / "m.onnx", {"sources": "{}"})
    rng = np.random.default_rng(0)
    window = rng.normal(size=(60, 2, 306)).astype(np.float32)
    # Includes intervals outside the 0.1 to 4 s limits.
    rr = rng.uniform(0.01, 6, (60, 4)).astype(np.float32)
    assert largest_difference(models, tmp_path / "m.onnx", window, rr) < 1e-4


def test_service_does_not_need_pytorch():
    code = "import sys, pulsedefer.serving.api; assert not {'torch', 'wfdb'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, env=_env())


def _env():
    import os

    return {**os.environ, "PYTHONPATH": str(MANIFESTS.parent / "src")}


@pytest.mark.parametrize("size", [7, 360, 3000])
def test_events_do_not_depend_on_chunk_size(network, size):
    x, _ = synthetic_ecg()

    def order(events):
        return sorted(events, key=lambda e: (e["type"], e["time"]))

    a, b = order(run(network, x)), order(run(network, x, size))
    assert [{**e, "prob": 0} for e in a] == [{**e, "prob": 0} for e in b]
    for p, q in zip(beats(a), beats(b), strict=True):
        assert p.get("prob", {}) == pytest.approx(q.get("prob", {}), abs=2e-5)


def test_known_signal_gives_the_recorded_answers(network):
    """Catches differences between computers and library versions."""
    x, _ = synthetic_ecg()
    expected, got = json.loads(GOLDEN.read_text(encoding="utf-8")), beats(run(network, x))
    assert len(got) == len(expected)
    for g, e in zip(got, expected, strict=True):
        assert {**g, "prob": 0} == {**e, "prob": 0}
        assert g.get("prob", {}) == pytest.approx(e.get("prob", {}), abs=1e-3)


def test_starting_beats_go_to_a_human_and_skip_the_network():
    fake = FakeNetwork(1, 0, 0)
    got = beats(run(fake, steady(60)))
    early = [e for e in got if e["sample"] < RPeakDetector.LEARN]
    assert early and all(e["reasons"] == ["starting"] and not e["automated"] for e in early)
    assert fake.beats == len(got) - len(early)


def test_confident_readable_beats_are_automated_and_unsure_ones_are_not():
    sure = beats(run(FakeNetwork(0.995, 0.005, 0), steady(60)))[5:]
    assert sure and all(e["automated"] and e["reasons"] == [] for e in sure)
    unsure = beats(run(FakeNetwork(0.99, 0.01, 0), steady(60)))[5:]
    assert unsure and all(e["reasons"] == ["unsure"] and not e["automated"] for e in unsure)


def test_fast_rhythm_is_never_called_normal_automatically():
    # Eight beats at 150 bpm are needed before the rule applies.
    normal = beats(run(FakeNetwork(1, 0, 0), steady(150)))[-20:]
    assert all("fast_rhythm" in e["reasons"] and not e["automated"] for e in normal)
    other = beats(run(FakeNetwork(0, 0, 1), steady(150)))[-20:]
    assert all("fast_rhythm" not in e["reasons"] for e in other)


def test_lost_signal_is_reported_even_without_beats():
    x = np.concatenate([steady(60, 30), np.zeros(20 * FS)])
    events = [e for e in run(FakeNetwork(1, 0, 0), x) if e["type"] == "quality"]
    assert events[-1]["readable"] is False
    assert 30 < events[-1]["time"] < 35


def send(ws, x, size=36):
    for i in range(0, len(x), size):
        ws.send_bytes(x[i : i + size].astype("<f4").tobytes())


def test_stream_gives_the_same_events_as_the_engine(client, network):
    x = synthetic_ecg(20)[0].astype(np.float32)
    expected = run(network, x)
    with client.websocket_connect("/stream") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["sample_rate"] == FS
        send(ws, x)
        assert [ws.receive_json() for _ in expected] == expected


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("text", "binary"),
        (b"", "floats"),
        (b"123", "floats"),
        (np.array([1, np.nan], "<f4").tobytes(), "NaN"),
        (bytes(api.MAX_BYTES + 4), "at most"),
    ],
)
def test_bad_input_is_refused_with_a_reason(client, message, reason):
    with client.websocket_connect("/stream") as ws:
        ws.receive_json()
        ws.send_text(message) if isinstance(message, str) else ws.send_bytes(message)
        error = ws.receive_json()
        assert error["type"] == "error" and reason in error["message"]
        assert ws.receive()["type"] == "websocket.close"


def test_sessions_are_separate_limited_and_released(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_SESSIONS", 2)
    x = synthetic_ecg(12)[0]
    with client.websocket_connect("/stream") as a, client.websocket_connect("/stream") as b:
        assert a.receive_json()["type"] == b.receive_json()["type"] == "hello"
        with client.websocket_connect("/stream") as c:
            assert "in use" in c.receive_json()["message"]
        send(a, x)
        first = a.receive_json()
        send(b, x)
        assert b.receive_json() == first
    assert client.get("/health").json()["sessions"] == 0


def test_health_names_the_model(client, network):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_sha256"] == network.sha256


CLIPS = MODEL.with_name("static") / "clips"


def clip(name):
    manifest = json.loads((CLIPS / "clips.json").read_text(encoding="utf-8"))
    steps = np.frombuffer((CLIPS / f"{name}.bin").read_bytes(), "<i2")
    return steps * manifest["millivolts_per_step"], manifest["clips"].get(name)


def test_demo_page_and_all_its_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Not a medical device" in page.text
    for path in ("demo.js", "demo.css", "clips/clips.json"):
        assert client.get(f"/{path}").status_code == 200
    names = [*json.loads((CLIPS / "clips.json").read_text())["clips"], *NOISE]
    assert {p.stem for p in CLIPS.glob("*.bin")} == set(names)
    for name in names:
        assert len(client.get(f"/clips/{name}.bin").content) == 2 * 90 * FS


NOISE = ("noise_bw", "noise_ma", "noise_em")


def test_demo_clips_carry_labels_and_noise_levels():
    for name in json.loads((CLIPS / "clips.json").read_text())["clips"]:
        x, info = clip(name)
        assert len(info["labels"]) == len(info["beats"]) and set(info["labels"]) <= set("NSV")
        assert 0 <= min(info["beats"]) and max(info["beats"]) < len(x)
        assert all(gain > 0 for gain in info["noise_gain"].values())


def test_demo_descriptions_are_true_for_validation_clips(network):
    """The known failure comes from a locked test, so it is never used as a check."""
    steady = beats(run(network, clip("steady")[0]))
    assert np.mean([e["automated"] for e in steady]) > 0.9
    assert {e["suggestion"] for e in steady if e["automated"]} == {"N"}
    fast = beats(run(network, clip("fast")[0]))
    assert len(fast) > 200 and not any(e["automated"] for e in fast)
    mixed = [e for e in beats(run(network, clip("ventricular")[0])) if e["suggestion"] == "V"]
    assert {e["automated"] for e in mixed} == {True, False}


@pytest.mark.parametrize("file", ["README.md", "src/pulsedefer/serving/static/index.html"])
def test_published_numbers_match_the_locked_reports(file):
    text = (MANIFESTS.parent / file).read_text(encoding="utf-8")
    for split in ("ds2", "incart"):
        path = MANIFESTS.parent / "reports" / f"final_{split}.json"
        policy_result = json.loads(path.read_text(encoding="utf-8"))["policy"]
        used = policy_result["in_use"]
        for value, digits in (
            (policy_result["no_deferral"]["silent_all"], 2),
            (used["silent_all"], 2),
            (used["deferred"], 1),
            (used["silent_S"], 1),
        ):
            assert f"{100 * value['value']:.{digits}f}%" in text

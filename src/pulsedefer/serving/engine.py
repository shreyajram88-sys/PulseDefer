"""Run one patient's live signal through the frozen pipeline, network and policy.

The signal, network and decision rules are the ones used in the locked tests. This module
only keeps the state between chunks and explains each decision.
"""

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from pulsedefer.conformal import policy
from pulsedefer.signal.filters import FS
from pulsedefer.signal.rpeak import RPeakDetector
from pulsedefer.signal.stream import Beat, BeatStream

MODEL = Path(__file__).with_name("pulsedefer.onnx")
CLASSES = ("N", "S", "V")


class Network:
    """The exported networks. One instance can serve every session."""

    def __init__(self, path: Path = MODEL):
        content = path.read_bytes()
        options = ort.SessionOptions()
        # One beat is too little work to share between cores.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(content, options, providers=["CPUExecutionProvider"])
        self.sha256 = hashlib.sha256(content).hexdigest()
        metadata = self._session.get_modelmeta().custom_metadata_map
        self.sources: dict[str, str] = json.loads(metadata.get("sources", "{}"))
        self.start = np.zeros(self._session.get_inputs()[2].shape, np.float32)

    def __call__(
        self, window: np.ndarray, rr: np.ndarray, state: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Probabilities (1, 3) for one beat, and the memory to pass in with the next."""
        inputs = {"window": window, "rr": rr, "state": state}
        prob, state = self._session.run(["prob", "next_state"], inputs)
        return prob, state


class LiveSession:
    """One patient, from the first sample to the last. Start a new one after any gap."""

    def __init__(self, network: Network):
        self._network = network
        self._state = network.start
        self._stream = BeatStream()
        self._rr: deque[float] = deque(maxlen=policy.RUN)
        self._samples = 0
        self._readable: bool | None = None

    def push(self, chunk: np.ndarray) -> list[dict]:
        """Add raw 360 Hz samples; return beat and signal-quality events."""
        beats = self._stream.push(chunk)
        before = self._samples // FS
        self._samples += len(chunk)
        events = []
        # Reported even when no beat is found, because noise can hide beats.
        for second in range(before + 1, self._samples // FS + 1):
            readable = bool(self._stream.quality.readable_at(second * FS))
            if readable != self._readable:
                self._readable = readable
                events.append({"type": "quality", "time": float(second), "readable": readable})
        return events + [self._beat(b) for b in beats]

    def _beat(self, beat: Beat) -> dict:
        event = {
            "type": "beat",
            "sample": int(beat.r),
            "time": round(float(beat.r / FS), 3),
            "ready": round(float(beat.ready_at / FS), 3),
        }
        if beat.r < RPeakDetector.LEARN:
            # The tests never scored these beats, so the network does not see them here either.
            return {**event, "automated": False, "reasons": ["starting"], "suggestion": None}
        window = np.stack([beat.window, beat.window - beat.typical])[None]
        prob, self._state = self._network(window, beat.rr[None], self._state)
        self._rr.append(float(beat.rr[0]))
        rr = np.array(self._rr, dtype=np.float32)
        fast = policy.sustained_fast(rr, np.zeros(len(rr)))[-1:]
        automated = bool(policy.decide(prob, fast, np.array([beat.readable]))[0])
        top = int(prob[0].argmax())
        reasons = []
        if not automated:
            if not beat.readable:
                reasons.append("unreadable")
            if prob[0, top] < policy.MIN_CONFIDENCE:
                reasons.append("unsure")
            if fast[0] and top == policy.NORMAL:
                reasons.append("fast_rhythm")
        return {
            **event,
            "automated": automated,
            "reasons": reasons,
            "suggestion": CLASSES[top],
            "prob": dict(zip(CLASSES, (round(float(p), 5) for p in prob[0]), strict=True)),
        }

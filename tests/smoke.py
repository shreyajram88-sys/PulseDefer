"""Stream 20 seconds of made-up ECG to a running service. Needs only the service's packages."""

import json
import sys

import numpy as np
from websockets.sync.client import connect

FS = 360
t = np.arange(20 * FS) / FS
x = np.random.default_rng(0).normal(0, 0.005, len(t))
for r in np.arange(0.5, 20, 0.9):
    x += np.exp(-0.5 * ((t - r) / 0.012) ** 2)

port = sys.argv[1] if len(sys.argv) > 1 else "8000"
with connect(f"ws://127.0.0.1:{port}/stream") as ws:
    assert json.loads(ws.recv(timeout=10))["type"] == "hello"
    for i in range(0, len(x), 36):
        ws.send(x[i : i + 36].astype("<f4").tobytes())
    beats = 0
    while beats < 18:
        event = json.loads(ws.recv(timeout=10))
        assert event["type"] in ("beat", "quality"), event
        beats += event["type"] == "beat"
print(f"ok: {beats} beats")

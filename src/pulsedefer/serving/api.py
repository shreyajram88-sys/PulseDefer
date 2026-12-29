"""Live WebSocket service. Start it with `python -m pulsedefer.serving.api`.

Open the address in a browser for the demo page. To use the service directly, connect to
/stream and send binary messages of raw single-lead ECG: 360 Hz, millivolts, little-endian
32-bit floats. The service answers with JSON events:

    hello    once, with the expected format and the model fingerprint
    quality  whenever the signal becomes readable or unreadable
    beat     automated true or false; if false, `reasons` says why a human should look
    error    the input was not usable; the connection then closes

One connection is one patient. Reconnect after a gap. Research demo, not a medical device.
"""

import argparse
import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from pulsedefer.conformal import policy
from pulsedefer.signal.filters import FS

from .engine import CLASSES, LiveSession, Network

MAX_SECONDS = 10  # of signal in one message
MAX_BYTES = MAX_SECONDS * FS * 4
MAX_SESSIONS = 8
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.network = Network()
    app.state.sessions = 0
    yield


app = FastAPI(title="PulseDefer", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "pid": os.getpid(),
        "model_sha256": app.state.network.sha256,
        "min_confidence": policy.MIN_CONFIDENCE,
        "sessions": app.state.sessions,
        "max_sessions": MAX_SESSIONS,
    }


def samples(message: dict) -> np.ndarray:
    """Read one message, or raise ValueError with a reason the client can act on."""
    data = message.get("bytes")
    if data is None:
        raise ValueError("send binary messages, not text")
    if len(data) == 0 or len(data) % 4:
        raise ValueError("expected little-endian 32-bit floats")
    if len(data) > MAX_BYTES:
        raise ValueError(f"send at most {MAX_SECONDS} seconds per message")
    chunk = np.frombuffer(data, dtype="<f4")
    if not np.isfinite(chunk).all():
        raise ValueError("samples contain NaN or infinite values")
    return chunk


@app.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    await ws.accept()
    if app.state.sessions >= MAX_SESSIONS:
        await ws.send_json({"type": "error", "message": "all sessions are in use"})
        await ws.close(1013)
        return
    app.state.sessions += 1
    try:
        session = LiveSession(app.state.network)
        await ws.send_json(
            {
                "type": "hello",
                "sample_rate": FS,
                "format": "float32 little-endian, millivolts",
                "max_seconds_per_message": MAX_SECONDS,
                "classes": CLASSES,
                "model_sha256": app.state.network.sha256,
                "notice": "Research demo, not a medical device.",
            }
        )
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            try:
                chunk = samples(message)
            except ValueError as error:
                await ws.send_json({"type": "error", "message": str(error)})
                await ws.close(1003)
                return
            for event in session.push(chunk):
                await ws.send_json(event)
            # A client replaying a file faster than real time must not starve the others.
            await asyncio.sleep(0)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("session failed")
        await ws.close(1011)
    finally:
        app.state.sessions -= 1


# Last, so that it does not hide the routes above.
app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 also accepts other machines")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, ws_max_size=2 * MAX_BYTES)


if __name__ == "__main__":
    main()

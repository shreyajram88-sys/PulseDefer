"""Check the live service against the evaluated system, on validation patients only.

serving compare           replay every recording in 100 ms chunks and compare each beat
serving soak [minutes]    run real connections in real time and watch delay and memory
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pulsedefer.data.beats import load_beats
from pulsedefer.data.labels import target_class
from pulsedefer.data.recordings import load, match
from pulsedefer.serving.engine import CLASSES, LiveSession, Network
from pulsedefer.signal.filters import FS

REPO = Path(__file__).parents[3]
REPORT = REPO / "reports" / "serving.json"
CHUNK = FS // 10  # 100 ms
PORT = 8765


def validation() -> list[dict]:
    manifest = json.loads((REPO / "manifests" / "splits.json").read_text(encoding="utf-8"))
    return manifest["splits"]["val"]


def save(section: str, result: dict) -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
    report[section] = result
    REPORT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


def summary(values: np.ndarray, digits: int = 1) -> dict[str, float]:
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    named = {"median": p50, "p95": p95, "p99": p99, "max": values.max()}
    return {k: round(float(v), digits) for k, v in named.items()}


def replay(item: dict) -> dict[str, np.ndarray]:
    """Run one recording live and keep the beats that the offline evaluation keeps."""
    x, reference, symbols, scored = load(item["source"], item["record"], item["channel"])
    session, beats, delay, work = LiveSession(Network()), [], [], []
    for i in range(0, len(x), CHUNK):
        start = time.perf_counter()
        events = session.push(x[i : i + CHUNK])
        work.append(time.perf_counter() - start)
        for e in events:
            if e["type"] == "beat" and scored[e["sample"]]:
                beats.append(e)
                delay.append((min(i + CHUNK, len(x)) - e["sample"]) / FS + work[-1])
    keep = scored[reference]
    pairs = match(reference[keep], np.array([e["sample"] for e in beats], dtype=int))
    unclassifiable = {j for i, j in pairs if target_class(str(symbols[keep][i])) is None}
    used = [e for j, e in enumerate(beats) if j not in unclassifiable]
    return {
        "prob": np.array([[e["prob"][c] for c in CLASSES] for e in used]),
        "automated": np.array([e["automated"] for e in used]),
        "delay_ms": 1000 * np.array(delay),
        "work_ms": 1000 * np.array(work),
        "unclassifiable": np.array(len(unclassifiable)),
    }


def compare() -> None:
    from pulsedefer.conformal.policy import decide, sustained_fast
    from pulsedefer.evaluation.stress import networks
    from pulsedefer.models.train import channels, predict
    from pulsedefer.serving.engine import MODEL
    from pulsedefer.serving.export import frozen_networks, largest_difference

    items, beats = validation(), load_beats("val")
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        parts = list(pool.map(replay, items))
    live = {k: np.concatenate([np.atleast_1d(p[k]) for p in parts]) for k in parts[0]}
    if len(live["prob"]) != len(beats.y):
        raise SystemExit("The live service found different beats from the offline evaluation.")
    everyone = np.ones(len(items), dtype=bool)
    offline = np.mean([predict(m, beats, everyone) for m in networks()], axis=0)
    auto = decide(offline, sustained_fast(beats.rr[:, 0], beats.patient), beats.readable)
    models = frozen_networks()[0]
    logit_gap = max(
        largest_difference(models, MODEL, channels(beats, own, True).numpy(), beats.rr[own])
        for own in (beats.patient == p for p in range(len(items)))
    )
    gap = np.abs(live["prob"] - offline).max(axis=1)

    def rates(prob: np.ndarray, automated: np.ndarray) -> dict[str, float]:
        real = beats.y >= 0
        wrong = (automated & real & (prob.argmax(axis=1) != beats.y)).sum()
        unseen = (beats.missed - beats.missed_unreadable).sum()
        return {
            "deferred": round(float((~automated).mean()), 4),
            "silent_error": round(float((wrong + unseen) / (real.sum() + beats.missed.sum())), 4),
        }

    save(
        "compare",
        {
            "beats": len(beats.y),
            "unclassifiable_beats": int(live["unclassifiable"].sum()),
            "largest_logit_difference_same_beats_on_cpu": float(f"{logit_gap:.2g}"),
            "largest_probability_difference": round(float(gap.max()), 6),
            "patients_with_a_difference_over_0.001": sorted(
                str(s) for s in beats.subjects[np.unique(beats.patient[gap > 1e-3])]
            ),
            "different_top_class": int((live["prob"].argmax(1) != offline.argmax(1)).sum()),
            "different_decisions": int((live["automated"] != auto).sum()),
            "live": rates(live["prob"], live["automated"]),
            "offline": rates(offline, auto),
            "r_peak_to_decision_ms": summary(live["delay_ms"], 0),
            "work_per_100ms_chunk_ms": summary(live["work_ms"], 2),
        },
    )


def memory_mb(pid: int) -> float:
    """Memory in use by a process, without an extra package."""
    if sys.platform == "win32":
        command = ["tasklist", "/fi", f"PID eq {pid}", "/fo", "csv", "/nh"]
        row = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        return int("".join(c for c in row.rsplit('","', 1)[-1] if c.isdigit())) / 1024
    pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1e6


def start_server() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "pulsedefer.serving.api", "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


async def client(x: np.ndarray, wait: float, delays: list[float], lag: list[float]) -> list[dict]:
    """Send one patient's signal at the speed it would arrive from a device."""
    from websockets.asyncio.client import connect

    await asyncio.sleep(wait)
    events: list[dict] = []
    async with connect(f"ws://127.0.0.1:{PORT}/stream") as ws:
        assert json.loads(await ws.recv())["type"] == "hello"
        start = time.perf_counter()

        async def listen() -> None:
            async for message in ws:
                now, event = time.perf_counter() - start, json.loads(message)
                events.append(event)
                if event["type"] == "beat":
                    delays.append(1000 * (now - event["sample"] / FS))

        listener = asyncio.create_task(listen())
        for i in range(0, len(x), CHUNK):
            due = start + (i + CHUNK) / FS
            await asyncio.sleep(max(0, due - time.perf_counter()))
            lag.append(1000 * (time.perf_counter() - due))
            await ws.send(x[i : i + CHUNK].tobytes())
        await asyncio.sleep(1)
        await ws.close()
        await listener
    return events


async def soak(minutes: float) -> None:
    items = validation()[:8]
    length = int(minutes * 60 * FS)
    signals = []
    for item in items:
        x = load(item["source"], item["record"], item["channel"])[0].astype("<f4")
        signals.append(np.tile(x, -(-length // len(x)))[:length])
    server = start_server()

    def health() -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
            return json.loads(r.read())

    try:
        for _ in range(60):
            try:
                pid = health()["pid"]
                break
            except OSError:
                await asyncio.sleep(0.5)
        else:
            raise SystemExit("The service did not start.")
        delays, lag, memory = [], [], []
        # Different starting moments, as real patients would have.
        jobs = [
            asyncio.create_task(client(x, 0.13 * k, delays, lag)) for k, x in enumerate(signals)
        ]
        while not all(j.done() for j in jobs):
            memory.append(await asyncio.to_thread(memory_mb, pid))
            await asyncio.wait(jobs, timeout=max(5, 60 * minutes / 60))
        live = [j.result() for j in jobs]
        await asyncio.sleep(0.5)
        left_open = health()["sessions"]
    finally:
        server.terminate()
        log = server.communicate(timeout=20)[1]

    def direct(x: np.ndarray) -> list[dict]:
        session = LiveSession(network)
        return [e for i in range(0, len(x), CHUNK) for e in session.push(x[i : i + CHUNK])]

    network = Network()
    same = [a == direct(x) for a, x in zip(live, signals, strict=True)]
    settled = memory[max(1, len(memory) // 6) :] or memory
    save(
        "soak",
        {
            "minutes": minutes,
            "connections": len(signals),
            "beats": len(delays),
            "connections_matching_direct_replay": sum(same),
            "sessions_left_open": left_open,
            "server_errors": log.count("Traceback"),
            "r_peak_to_decision_ms": summary(np.array(delays), 0),
            "client_send_lag_ms": summary(np.array(lag), 1),
            "memory_mb": {
                "after_warm_up": round(settled[0], 1),
                "end": round(settled[-1], 1),
                "max": round(max(memory), 1),
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["compare", "soak"])
    parser.add_argument("minutes", nargs="?", type=float, default=60)
    args = parser.parse_args()
    if args.command == "compare":
        compare()
    else:
        asyncio.run(soak(args.minutes))


if __name__ == "__main__":
    main()

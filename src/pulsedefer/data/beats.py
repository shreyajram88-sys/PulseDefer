"""Build labelled beats by running recordings through the serving stream."""

import json
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .download import data_root
from .labels import CLASSES, target_class

REPO = Path(__file__).parents[3]
NO_BEAT = -1  # a detection with no reference beat nearby


class Beats(NamedTuple):
    window: np.ndarray  # (n, 306) float32
    typical: np.ndarray  # (n, 306) float32, see signal.features.TypicalBeat
    rr: np.ndarray  # (n, 4) float32
    y: np.ndarray  # (n,) index into CLASSES, or NO_BEAT
    fusion: np.ndarray  # (n,) true where V came from the F class
    patient: np.ndarray  # (n,) index into subjects
    subjects: np.ndarray  # (p,) subject IDs
    missed: np.ndarray  # (p, 3) reference beats per class that were never detected
    readable: np.ndarray  # (n,) false where the signal-quality gate is closed
    missed_unreadable: np.ndarray  # (p, 3) missed beats inside marked stretches, so not silent
    unreadable_time: np.ndarray  # (p,) share of the recording marked UNREADABLE


def beats_path(split: str) -> Path:
    return data_root() / "processed" / f"{split}.npz"


def load_beats(split: str) -> Beats:
    with np.load(beats_path(split)) as f:
        return Beats(**{k: f[k] for k in Beats._fields})


def assemble(items: list[dict], parts: list[dict]) -> Beats:
    return Beats(
        **{
            k: np.concatenate([p[k] for p in parts])
            for k in ("window", "typical", "rr", "y", "fusion", "readable")
        },
        patient=np.repeat(np.arange(len(parts)), [len(p["y"]) for p in parts]),
        subjects=np.array([i["subject"] for i in items]),
        **{
            k: np.stack([p[k] for p in parts])
            for k in ("missed", "missed_unreadable", "unreadable_time")
        },
    )


def label_record(
    item: dict, corrupt: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Run one recording. `corrupt(signal, r_peaks)` may alter the raw signal first."""
    from pulsedefer.signal.stream import BeatStream

    from .recordings import load, match

    x, reference, symbols, scored = load(item["source"], item["record"], item["channel"])
    if corrupt is not None:
        x = corrupt(x, reference)
    keep = scored[reference]
    reference, symbols = reference[keep], symbols[keep]
    stream = BeatStream()
    beats = [b for b in stream.push(x) if scored[b.r]]
    pairs = match(reference, np.array([b.r for b in beats], dtype=int))

    symbol_of = {j: str(symbols[i]) for i, j in pairs}
    usable = [
        j for j in range(len(beats)) if j not in symbol_of or target_class(symbol_of[j]) is not None
    ]  # drops beats annotated as unclassifiable (Q)
    found = {i for i, _ in pairs}
    lost = [i for i in range(len(symbols)) if i not in found]
    missed = [target_class(str(symbols[i])) for i in lost]
    marked = [c for i, c in zip(lost, missed, strict=True) if not stream.readable_at(reference[i])]
    return {
        "window": np.array([beats[j].window for j in usable], np.float32).reshape(-1, 306),
        "typical": np.array([beats[j].typical for j in usable], np.float32).reshape(-1, 306),
        "rr": np.array([beats[j].rr for j in usable], np.float32).reshape(-1, 4),
        "y": np.array(
            [
                CLASSES.index(target_class(symbol_of[j])) if j in symbol_of else NO_BEAT
                for j in usable
            ],
            dtype=np.int8,
        ),
        "fusion": np.array([symbol_of.get(j) == "F" for j in usable], dtype=bool),
        "readable": np.array([beats[j].readable for j in usable], dtype=bool),
        "missed": np.array([missed.count(c) for c in CLASSES]),
        "missed_unreadable": np.array([marked.count(c) for c in CLASSES]),
        "unreadable_time": np.array(1 - stream.quality.readable.mean()),
    }


def main() -> None:
    manifest = json.loads((REPO / "manifests" / "splits.json").read_text(encoding="utf-8"))
    beats_path("train").parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        for split, items in manifest["splits"].items():
            parts = list(pool.map(label_record, items))
            beats = assemble(items, parts)
            np.savez(beats_path(split), **beats._asdict())
            counts = {c: int((beats.y == k).sum()) for k, c in enumerate(CLASSES)}
            print(
                split,
                counts,
                "no beat:",
                int((beats.y == NO_BEAT).sum()),
                "missed:",
                beats.missed.sum(axis=0).tolist(),
            )


if __name__ == "__main__":
    main()

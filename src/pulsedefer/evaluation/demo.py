"""Cut the short recordings used by the demo page. Needs the downloaded datasets.

The examples are chosen by hand to show different behaviour, including a known failure, so
their results are illustrations and not a measure of accuracy.
"""

import json
from pathlib import Path

import numpy as np

from pulsedefer.data.labels import CLASSES, target_class
from pulsedefer.data.recordings import load
from pulsedefer.noise.nstdb import KINDS, noise_power, recording, signal_power
from pulsedefer.signal.filters import FS

FOLDER = Path(__file__).parents[1] / "serving" / "static" / "clips"
SECONDS = 90
SCALE = 0.0005  # millivolts per stored step
CLIPS = {
    "steady": ("mitdb", "101", 1110),
    "ventricular": ("svdb", "865", 1590),
    "fast": ("svdb", "865", 750),
    "failure": ("mitdb", "232", 1470),  # from the DS2 locked test, shown after it was run
}


def store(name: str, x: np.ndarray) -> np.ndarray:
    """Save as 16-bit steps and return the signal exactly as the page will read it."""
    steps = np.round((x - np.median(x)) / SCALE)
    if np.abs(steps).max() > 32767:
        raise ValueError(f"{name} does not fit in 16 bits")
    (FOLDER / f"{name}.bin").write_bytes(steps.astype("<i2").tobytes())
    return steps * SCALE


def main() -> None:
    from pulsedefer.data.build import channel_index

    FOLDER.mkdir(parents=True, exist_ok=True)
    length = SECONDS * FS
    noise = {k: store(f"noise_{k}", recording(k)[:length]) for k in KINDS}
    clips = {}
    for name, (source, record, start) in CLIPS.items():
        x, at, symbols, _ = load(source, record, channel_index(source, record))
        first = start * FS
        inside = (at >= first) & (at < first + length)
        beats = at[inside] - first
        x = store(name, x[first : first + length])
        clips[name] = {
            "record": f"{source}/{record}",
            "start_seconds": start,
            "beats": beats.tolist(),
            "labels": "".join(target_class(str(s)) for s in symbols[inside]),
            # Multiply noise by this for 0 dB, as in noise/nstdb.py.
            "noise_gain": {
                k: round(float(np.sqrt(signal_power(x, beats) / noise_power(n))), 5)
                for k, n in noise.items()
            },
        }
        counts = {c: clips[name]["labels"].count(c) for c in CLASSES}
        print(name, counts, clips[name]["noise_gain"])
    manifest = {"sample_rate": FS, "millivolts_per_step": SCALE, "clips": clips}
    text = json.dumps(manifest, separators=(",", ":"))
    (FOLDER / "clips.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

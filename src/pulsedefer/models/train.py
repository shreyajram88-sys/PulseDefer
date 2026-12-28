"""Train the network. Cross-validation uses the same patient folds as the baseline."""

import argparse
import ctypes
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pulsedefer.data.beats import Beats, beats_path, load_beats
from pulsedefer.data.download import data_root

from .resnet1d import BeatNet

REPO = Path(__file__).parents[3]
LENGTH = 128  # beats per training sequence, about 90 seconds
BATCH = 8  # sequences
EPOCHS = 12  # fixed in advance; the held-out fold is never used to stop early


def sequences(patient: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Start indices of LENGTH-beat runs that stay inside one patient, shuffled."""
    starts = []
    for p in np.unique(patient):
        own = np.flatnonzero(patient == p)
        first = own[0] + rng.integers(min(LENGTH, max(1, len(own) - LENGTH)))
        starts.append(np.arange(first, own[-1] + 2 - LENGTH, LENGTH))
    out = np.concatenate(starts)
    rng.shuffle(out)
    return out


def channels(beats: Beats, keep: np.ndarray, typical: bool) -> torch.Tensor:
    """Network input of shape (n, 1 or 2, 306)."""
    window = beats.window[keep]
    parts = [window, window - beats.typical[keep]] if typical else [window]
    return torch.from_numpy(np.stack(parts, axis=1))


def fit(
    beats: Beats,
    use: np.ndarray,
    memory: bool,
    typical: bool,
    seed: int,
    epochs: int = EPOCHS,
    device: str = "cuda",
) -> BeatNet:
    """Train on the patients selected by the boolean mask `use` (one entry per patient)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keep = use[beats.patient]
    patient = beats.patient[keep]
    window = channels(beats, keep, typical).to(device)
    rr = torch.from_numpy(beats.rr[keep]).to(device)
    y = torch.from_numpy(beats.y[keep].astype(np.int64)).to(device)

    counts = np.bincount(beats.y[keep & (beats.y >= 0)], minlength=3)
    weight = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-1)
    model = BeatNet(memory, typical).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * (len(sequences(patient, np.random.default_rng(0))) // BATCH + 2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    offsets = torch.arange(LENGTH, device=device)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    model.train()
    done = 0
    for _ in range(epochs):
        starts = torch.from_numpy(sequences(patient, rng)).to(device)
        for batch in starts.split(BATCH):
            if len(batch) < 2 or done >= steps:
                continue
            index = batch[:, None] + offsets
            x = window[index]
            gain = 1 + 0.2 * (2 * torch.rand(len(batch), 1, 1, 1, device=device) - 1)
            shift = int(rng.integers(-4, 5))  # detector timing error, about +/-11 ms
            with torch.autocast(device, torch.float16, enabled=amp):
                logits, _ = model(torch.roll(x * gain, shift, dims=-1), rr[index])
                loss = loss_fn(logits.flatten(0, 1).float(), y[index].flatten())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            done += 1
    return model.eval()


@torch.no_grad()
def predict(model: BeatNet, beats: Beats, use: np.ndarray) -> np.ndarray:
    """Probabilities for selected patients, each run start to finish as in a live stream."""
    device = next(model.parameters()).device
    typical = model.shape[0].in_channels == 3
    out = np.full((len(beats.y), 3), np.nan)
    for p in np.flatnonzero(use):
        own = beats.patient == p
        logits, _ = model(
            channels(beats, own, typical)[None].to(device),
            torch.from_numpy(beats.rr[own])[None].to(device),
        )
        out[own] = logits[0].float().softmax(-1).cpu().numpy()
    return out


def fold_of_patient(beats: Beats) -> np.ndarray:
    folds = json.loads((REPO / "manifests" / "folds.json").read_text(encoding="utf-8"))
    return np.array([folds[str(s)] for s in beats.subjects])


def fold_cache() -> Path:
    """Folder for finished folds, renamed whenever the code or the beats change."""
    digest = hashlib.sha256(beats_path("train").read_bytes())
    for name in ("train.py", "resnet1d.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    folder = data_root() / "folds" / digest.hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cross_validate(beats: Beats, memory: bool, typical: bool, seed: int, name: str) -> np.ndarray:
    """Out-of-fold probabilities. Finished folds are saved, so a stopped run resumes."""
    fold, cache = fold_of_patient(beats), fold_cache()
    prob = np.zeros((len(beats.y), 3))
    for k in range(5):
        path, start = cache / f"{name}_fold{k}.npy", time.perf_counter()
        own = (fold == k)[beats.patient]
        if not path.exists():
            held_out = predict(fit(beats, fold != k, memory, typical, seed), beats, fold == k)[own]
            partial = path.with_suffix(".tmp.npy")
            np.save(partial, held_out)
            partial.replace(path)
            print(f"{name} fold {k}: {time.perf_counter() - start:.0f} s", flush=True)
        prob[own] = np.load(path)
    return prob


def on_battery() -> bool:
    """True on a Windows laptop running unplugged, where the GPU is heavily throttled."""
    if not hasattr(ctypes, "windll"):
        return False
    status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS; byte 0 is ACLineStatus
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(status)) and status[0] == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["cv", "final"])
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--typical", action="store_true", help="compare with typical beat")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if on_battery():
        raise SystemExit("Plug the laptop in first: the GPU runs at a fraction of its speed.")
    name = f"{'memory' if args.memory else 'single'}{'_typical' * args.typical}_s{args.seed}"
    beats = load_beats("train")
    start = time.perf_counter()
    if args.command == "cv":
        prob = cross_validate(beats, args.memory, args.typical, args.seed, name)
        np.save(data_root() / "processed" / f"net_{name}_oof.npy", prob)
    else:
        model = fit(
            beats, np.ones(len(beats.subjects), dtype=bool), args.memory, args.typical, args.seed
        )
        folder = data_root() / "models"
        folder.mkdir(exist_ok=True)
        torch.save(model.state_dict(), folder / f"net_{name}.pt")
        for split in ("val", "calib"):
            other = load_beats(split)
            everyone = np.ones(len(other.subjects), dtype=bool)
            path = data_root() / "processed" / f"net_{name}_{split}.npy"
            np.save(path, predict(model, other, everyone))
    print(f"{args.command} {name}: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()

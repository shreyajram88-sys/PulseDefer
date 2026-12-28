"""Download PhysioNet datasets outside the repo and verify their checksums."""

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATASETS = ("mitdb", "svdb", "incartdb")
# The rest of NSTDB is ready-made noisy ECG that PulseDefer does not use.
NOISE_FILES = tuple(f"{kind}.{ext}" for kind in ("bw", "em", "ma") for ext in ("hea", "dat"))


def data_root() -> Path:
    return Path(os.environ.get("PULSEDEFER_DATA", Path.home() / "pulsedefer-data"))


def dataset_dir(name: str) -> Path:
    return data_root() / "raw" / name


def verify(directory: Path, only: tuple[str, ...] | None = None) -> None:
    """Raise ValueError if any published file (or any in `only`) is missing or altered."""
    for line in (directory / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        if only is not None and name not in only:
            continue
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"checksum failed: {path}")


def unpack(archive: Path, target: Path) -> None:
    """Extract and verify a dataset. Some archives have a top-level folder, others do not."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "out"
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
        (sums,) = out.rglob("SHA256SUMS.txt")
        verify(sums.parent)
        sums.parent.rename(target)


def fetch(name: str) -> Path:
    """Return a verified dataset directory, downloading it if absent.

    The archive is deleted only after it unpacks and verifies, so a failure costs no download.
    """
    target = dataset_dir(name)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        archive = data_root() / "zips" / f"{name}.zip"
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            partial = archive.with_suffix(".part")
            url = f"https://physionet.org/content/{name}/get-zip/1.0.0/"
            with urllib.request.urlopen(url, timeout=60) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            partial.replace(archive)
        unpack(archive, target)
        archive.unlink()
    verify(target)
    return target


def fetch_noise() -> Path:
    """Return the verified NSTDB noise recordings, downloading them if absent."""
    target = dataset_dir("nstdb")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("SHA256SUMS.txt", *NOISE_FILES):
        if not (target / name).exists():
            url = f"https://physionet.org/files/nstdb/1.0.0/{name}"
            with urllib.request.urlopen(url, timeout=60) as src:
                (target / name).write_bytes(src.read())
    verify(target, NOISE_FILES)
    return target


if __name__ == "__main__":
    for dataset in DATASETS:
        print(f"{dataset}: verified at {fetch(dataset)}")
    print(f"nstdb: verified at {fetch_noise()}")

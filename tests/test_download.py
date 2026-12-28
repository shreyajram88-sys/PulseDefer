import hashlib
import zipfile

import pytest

from pulsedefer.data.download import unpack


def archive(path, folder, content=b"signal", listed=b"signal"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{folder}a.dat", content)
        z.writestr(f"{folder}SHA256SUMS.txt", f"{hashlib.sha256(listed).hexdigest()} a.dat\n")
    return path


@pytest.mark.parametrize("folder", ["", "data-1.0.0/"])
def test_unpacks_with_or_without_a_top_folder(tmp_path, folder):
    unpack(archive(tmp_path / "x.zip", folder), tmp_path / "out")
    assert (tmp_path / "out" / "a.dat").read_bytes() == b"signal"


def test_damaged_file_is_rejected_and_nothing_is_installed(tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        unpack(archive(tmp_path / "x.zip", "", content=b"damaged"), tmp_path / "out")
    assert [p.name for p in tmp_path.iterdir()] == ["x.zip"]

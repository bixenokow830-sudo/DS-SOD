"""Fetch the two task checkpoints and check SHA-256 before installation."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import shutil
import tempfile

URL = "https://github.com/bixenokow830-sudo/DS-SOD/releases/download/guarded-v1/"
EXPECTED = {
    "averaged.pt": "3b178f5b3d18f44539911854b1ef1d76b936848fcc1455166a2981941c06666e",
    "dense_fusion.pt": "66641ac9b27875cbd76e093e249a5850fbf9477a9a0f7e4382cb4d17bbcb1fb5",
}


def check(path, digest):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "weights"
    folder.mkdir(exist_ok=True)
    for name, digest in EXPECTED.items():
        path = folder / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=folder) as scratch:
                temp = Path(scratch) / name
                with urlopen(URL + name, timeout=180) as response, temp.open("wb") as out:
                    shutil.copyfileobj(response, out)
                check(temp, digest)
                temp.replace(path)
        check(path, digest)
        print("Verified", name)

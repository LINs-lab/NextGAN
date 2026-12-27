"""Prepare the pinned VBench v1 evaluator used by NextGAN."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "evaluation/vbench"
OUT = ROOT / "third_party/vbench"
REVISION = "45e79ec14e69a2187202c675d2dbce1a71843d53"
URL = f"https://codeload.github.com/Vchitect/VBench/tar.gz/{REVISION}"
ARCHIVE_SHA256 = "6e3b3cef744062b3b03d0a9e92edd953f82480a389547e93913694e94f53e228"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(folder, expected):
    for name, digest in expected.items():
        item = folder / name
        if not item.is_file() or item.is_symlink() or sha256(item) != digest:
            raise ValueError(f"Missing or modified VBench input: {item}")


def prepare(archive=None):
    expected = {}
    for line in (SPEC / "files.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    if OUT.exists():
        verify(OUT, expected)
        return
    with tempfile.TemporaryDirectory(dir=OUT.parent) as scratch:
        package = Path(scratch) / "vbench"
        if archive is None:
            archive = Path(scratch) / "source.tar.gz"
            with urllib.request.urlopen(URL, timeout=120) as source, archive.open("wb") as target:
                shutil.copyfileobj(source, target)
        if sha256(archive) != ARCHIVE_SHA256:
            raise ValueError("Unexpected VBench archive. Check the pinned revision and file digest.")
        with tarfile.open(archive, "r:gz") as src:
            for entry in src:
                parent, _, name = entry.name.partition("/")
                if parent != f"VBench-{REVISION}" or name not in expected:
                    continue
                target = package / name
                if not entry.isfile() or not target.resolve().is_relative_to(package):
                    raise ValueError(f"Invalid source entry: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with src.extractfile(entry) as data, target.open("xb") as out:
                    shutil.copyfileobj(data, out)
        subprocess.run(
            ["git", "apply", "--no-index", str(SPEC / "compatibility.patch")],
            cwd=package, check=True,
        )
        verify(package, expected)
        package.rename(OUT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, help=f"Use a local copy of {URL}")
    prepare(cli.parse_args().archive)
    print(f"Verified VBench at {OUT}")

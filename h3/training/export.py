"""Export a verified standalone H3 FL2VA training directory."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def export(destination):
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    inventory = "manifest.json"
    manifest = json.loads((ROOT / inventory).read_bytes())["files"]
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "training"
        stage.mkdir()
        for name, expected in manifest.items():
            source = (ROOT / name).resolve()
            if not source.is_relative_to(ROOT):
                raise ValueError(f"File outside the training package: {name}")
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Source SHA256 mismatch: {name}")
            target = stage / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        shutil.copyfile(ROOT / inventory, stage / inventory)
        license_file = ROOT / "LICENSE" if (ROOT / "LICENSE").is_file() else ROOT.parents[1] / "LICENSE"
        shutil.copyfile(license_file, stage / "LICENSE")
        os.rename(stage, destination)
    print(f"Verified {len(manifest)} files and exported {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory on a shared filesystem")
    export(parser.parse_args().destination)

"""Assemble the pinned SolarWM package for training, resuming or sampling."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(upstream, profile, output):
    manifest = json.loads((HERE / "sources.json").read_text())
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        package = Path(temporary) / "SolarWM"
        files = dict(manifest["package_files"])
        for path, digest in manifest["upstream_docs"].items():
            files[path] = ["upstream", digest]
        for path, (source, digest) in files.items():
            original = (upstream if source == "upstream" else HERE / "overlay") / path
            if checksum(original) != digest:
                raise ValueError(f"Source mismatch for {path}. Check revision {manifest['upstream_revision']}.")
            target = package / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        if profile != "optimized":
            subprocess.run(["git", "apply", "--no-index", str(HERE / "profiles" / f"{profile}.patch")],
                           check=True, cwd=package)
        paths = [p.relative_to(package).as_posix() for p in (package / "src").rglob("*") if p.is_file()]
        rows = (f"{checksum(package / path)}  {path}\n" for path in sorted(paths + ["pyproject.toml"]))
        actual = hashlib.sha256("".join(rows).encode()).hexdigest()
        if actual != manifest["profiles"][profile]:
            raise ValueError(f"Assembled {profile} package differs from the frozen source")
        package.rename(output)
    print(f"{profile} {actual} {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--profile", choices=("optimized", "sample"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.upstream.resolve(), args.profile, args.output.absolute())

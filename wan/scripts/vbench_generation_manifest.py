"""Bind VBench resume parameters and aggregate matching worker-group receipts."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


def _atomic_write(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _identity(manifest):
    return {key: value for key, value in manifest.items() if key not in {"status", "generation_id"}}


def _outputs_present(manifest):
    return all(Path(name).is_file() and Path(name).stat().st_size
               for row in manifest["videos"] for name in row["paths"])


def _groups_complete(output_dir, manifest):
    group_count = manifest["group_count"]
    for index in range(group_count):
        path = output_dir / f".group-{index:02d}.done"
        if not path.exists():
            return False
        receipt = json.loads(path.read_text(encoding="utf-8"))
        expected = sum(i % group_count == index for i in range(len(manifest["videos"])))
        if receipt != dict(generation_id=manifest["generation_id"], group_index=index, prompt_count=expected):
            return False
    return _outputs_present(manifest)


def prepare_manifest(output_dir, manifest):
    """Reject parameter changes before existing videos can be skipped or relabelled."""
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = _identity(manifest)
    path = output_dir / "manifest.json"
    existing = None
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if _identity(existing) != identity:
            raise ValueError("Refusing to mix VBench generations: existing manifest parameters differ")
        # Reuse receipts only for exactly the same saved generation identity.
        identity = _identity(existing)
        manifest.update(identity)
    generation_id = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    manifest["generation_id"] = generation_id
    if existing is not None:
        # Older manifests could claim completion after group 0 alone finished.
        # Require this protocol's identity before preserving that claim.
        if (existing.get("generation_id") == generation_id
                and (existing.get("status") != "complete" or _groups_complete(output_dir, manifest))):
            manifest["status"] = existing.get("status", "planned")
        else:
            manifest["status"] = "planned"
            _atomic_write(path, manifest)
    elif any(output_dir.glob("*.mp4")) or any(output_dir.glob(".group-*.done")):
        raise ValueError("Refusing to reuse VBench outputs without their matching manifest")
    else:
        _atomic_write(path, manifest)
    return generation_id


def complete_group(output_dir, manifest, group_index, prompt_count):
    """Only the last complete, matching group may publish global completion."""
    generation_id = manifest["generation_id"]
    group_count = manifest["group_count"]
    if not 0 <= group_index < group_count:
        raise ValueError("Invalid VBench group index")
    expected_count = sum(index % group_count == group_index for index in range(len(manifest["videos"])))
    if prompt_count != expected_count:
        raise ValueError("Incomplete VBench group prompt coverage")
    for index, row in enumerate(manifest["videos"]):
        if index % group_count == group_index:
            for filename in row["paths"]:
                path = Path(filename)
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Missing VBench group video: {path}")
    _atomic_write(output_dir / f".group-{group_index:02d}.done",
                  dict(generation_id=generation_id, group_index=group_index, prompt_count=prompt_count))
    if not _groups_complete(output_dir, manifest):
        return False
    manifest["status"] = "complete"
    _atomic_write(output_dir / "manifest.json", manifest)
    return True

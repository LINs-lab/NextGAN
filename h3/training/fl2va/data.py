"""Read FL2VA caches and select the same global batch on all ranks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_path(folder, sid):
    key = hashlib.sha1(sid.encode()).hexdigest()
    return folder / key[:2] / (key + ".pt")


def example(folder, sid, device):
    value = torch.load(bundle_path(folder, sid), weights_only=True, map_location="cpu")
    if "fields" in value:
        decoded = {}
        for name, field in value["fields"].items():
            if "tensor" in field:
                decoded[name] = field["tensor"]
            elif "value" in field:
                decoded[name] = field["value"]
            else:
                raise ValueError(f"Unsupported cached field {name}: {field.keys()}")
        value = decoded
    batch = {}
    rows = {"target_video_rows", "target_audio_rows", "condition_video_rows", "prompt_embeds"}
    for name, t in value.items():
        if isinstance(t, torch.Tensor):
            t = t.to(device)
            if name in rows and t.ndim == 2:
                t = t.unsqueeze(0)
        batch[name] = t
    return dict(batch, sample_id=sid, _diffusers_fl2va=True)


class TrainingData:
    def __init__(self, recipe, cache, asset_root, world):
        self.world = world
        self.plan = None
        self.sources = []
        self.identity = []
        self.bundle_hashes = {}
        self.verified_bundles = set()
        if asset_root is not None:
            if world not in (1, recipe["world_size"]):
                raise ValueError("The reference stream uses 16 ranks or rank zero for a single-GPU check")
            with np.load(asset_root / "reference_order.npz", allow_pickle=False) as plan:
                self.plan = plan["source"], plan["index"]
            specs = [
                (
                    row["name"],
                    row["extras"]["modality_mode"],
                    Path(row["cache_dir"].replace("$ASSET_ROOT", str(asset_root))),
                )
                for row in recipe["sources"]
            ]
        else:
            specs = [("fl2va", "joint_av", cache)]
        for name, mode, folder in specs:
            manifest = json.loads((folder / "manifest.json").read_bytes())
            ids = manifest["sample_ids"]
            if not ids or len(set(ids)) != len(ids) or manifest.get("completed") != len(ids):
                raise ValueError(f"Incomplete cache: {folder}")
            if asset_root is not None:
                binding = recipe["source_bindings"]["train"][name]
                selection = next(row for row in recipe["sources"] if row["name"] == name)
                path = Path(selection["manifest"].replace("$ASSET_ROOT", str(asset_root)))
                if digest(path) != binding["manifest_sha256"]:
                    raise ValueError(f"Training manifest changed for {name}")
                expected_ids = [
                    json.loads(line)["sample_id"] for line in path.read_text().splitlines() if line.strip()
                ]
                if ids != expected_ids:
                    raise ValueError(f"Cache order does not match the fixed sample stream for {name}")
            if asset_root is None:
                self.bundle_hashes = manifest["hashes"]
                if set(self.bundle_hashes) != set(ids):
                    raise ValueError("Incomplete bundle hash inventory")
            self.sources.append((name, mode, folder, ids))
            self.identity.append((name, mode, digest(folder / "manifest.json")))
        self.identity = json.loads(json.dumps(self.identity))
        self.validation = []
        if asset_root is not None:
            for row in recipe["validation_sources"]:
                self.validation.append(
                    (
                        row["name"],
                        row["extras"]["modality_mode"],
                        Path(row["cache_dir"].replace("$ASSET_ROOT", str(asset_root))),
                        recipe["source_bindings"]["validation"][row["name"]]["sample_id"],
                    )
                )
        else:
            name, mode, folder, ids = self.sources[0]
            self.validation.append((name, mode, folder, ids[0]))
        self.epoch = None
        self.permutation = None

    def read(self, folder, sid, device):
        if self.bundle_hashes and sid not in self.verified_bundles:
            if digest(bundle_path(folder, sid)) != self.bundle_hashes[sid]:
                raise ValueError(f"Encoded sample changed: {sid}")
            self.verified_bundles.add(sid)
        return example(folder, sid, device)

    def batch(self, step, rank, device):
        if self.plan is None:
            ids = self.sources[0][-1]
            epoch, offset = divmod(step * self.world + rank, len(ids))
            if epoch != self.epoch:
                self.permutation = torch.randperm(len(ids), generator=torch.Generator().manual_seed(epoch))
                self.epoch = epoch
            source, index = 0, int(self.permutation[offset])
        else:
            source = int(self.plan[0][step])
            index = int(self.plan[1][step, rank])
        name, mode, folder, ids = self.sources[source]
        batch = self.read(folder, ids[index], device)
        batch["h3_source"] = dict(name=name, index=source, modality_mode=mode)
        return batch

    def demos(self, device):
        for name, mode, folder, sid in self.validation:
            batch = self.read(folder, sid, device)
            batch["h3_source"] = dict(name=name, index=0, modality_mode=mode)
            yield name, batch

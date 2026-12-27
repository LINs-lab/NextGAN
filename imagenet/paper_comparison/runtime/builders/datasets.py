import os
from glob import glob

import torch
from safetensors import safe_open


class ImageNetLatentDataset(torch.utils.data.Dataset):
    """Load ImageNet latent shards and randomly choose original or flipped latents."""

    def __init__(self, root, multiplier=1.0):
        self.multiplier = float(multiplier)
        self.items = []
        for path in sorted(glob(os.path.join(root, "*.safetensors"))):
            with safe_open(path, framework="pt", device="cpu") as f:
                count = f.get_slice("labels").get_shape()[0]
            self.items.extend((path, index) for index in range(count))
        if not self.items:
            raise FileNotFoundError(f"No .safetensors latent shards found under {root}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, offset = self.items[index]
        with safe_open(path, framework="pt", device="cpu") as f:
            key = "latents_flip" if torch.rand(()) < 0.5 else "latents"
            latent = f.get_slice(key)[offset:offset + 1].squeeze(0)
            label = f.get_slice("labels")[offset:offset + 1].squeeze(0)
        return latent * self.multiplier, label


def build_dataset(cfg):
    data = cfg["data"]
    if data["name"] != "in1k_latent":
        raise ValueError("Expected ImageNet VA-VAE latent shards")
    dataset = ImageNetLatentDataset(data["data_dir"], multiplier=cfg["latent"]["multiplier"])
    return dataset, data["num_classes"]

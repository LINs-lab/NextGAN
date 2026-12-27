"""Validate the full cached F81 geometry without cropping or resizing."""

from method.data.webdataset import create_dataloader


def require_full81(sample):
    latent = sample["latents"]
    if latent.ndim != 4 or tuple(latent.shape) != (16, 21, 60, 104):
        raise ValueError(f"Full81 requires [16,21,60,104], got {tuple(latent.shape)}")
    return sample


def create_full81_dataloader(*, sample_transform=None, **kwargs):
    if sample_transform is not None:
        raise ValueError("Full81 validation must not be replaced")
    return create_dataloader(**kwargs, sample_transform=require_full81)

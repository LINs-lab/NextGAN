"""Per-sample valid-element means with explicit AV weighting."""
import math
import torch
from .types import VIDEO, AUDIO


def validate_audio_weight(weight):
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("audio_loss_weight must be finite and nonnegative")
    return float(weight)


def masked_sample_mean(values, mask):
    valid = mask.bool().expand_as(values)
    count = valid.flatten(1).sum(1)
    means = torch.where(valid, values, 0.0).flatten(1).sum(1) / count.clamp_min(1)
    return means, count > 0


def combine_modalities(video, audio, video_present, audio_present, weight=1.0):
    weight = validate_audio_weight(weight)
    denominator = video_present.float() + weight * audio_present.float()
    if bool((denominator == 0).any()):
        raise ValueError("each sample requires a valid positively weighted modality")
    return ((video + weight * audio) / denominator).mean()


def modality_means(values, metadata, weight=1.0):
    meta = metadata.expanded(values)
    video, vp = masked_sample_mean(values, (meta.valid_mask & (meta.modality_ids == VIDEO)).unsqueeze(-1))
    audio, ap = masked_sample_mean(values, (meta.valid_mask & (meta.modality_ids == AUDIO)).unsqueeze(-1))
    return combine_modalities(video, audio, vp, ap, weight), video.mean(), audio.mean()

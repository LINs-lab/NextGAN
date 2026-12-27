"""SolarWM camera-conditioned teacher features for video-only NextGAN2."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._nextgan.nextgan.types import VIDEO, FeatureMetadata, JointFeatures
from .distributed import broadcast_sp_tensor
from .layout import build_stage0p5_layout, patchify_video
from .torch_layout import build_row_timesteps


def pool_video_features(packed, layout, spatial_pool):
    """Exclude all conditioning/audio rows and pool positions with identical bins."""
    indices = torch.as_tensor(layout.target_video_indices, device=packed.device).long()
    positions = torch.as_tensor(layout.position_ids, device=packed.device).index_select(0, indices)
    h, w = layout.latent_height // 2, layout.latent_width // 2
    frames = indices.numel() // (h * w)
    ph, pw = spatial_pool
    if h % ph or w % pw:
        raise ValueError("feature pool must divide the spatial patch grid")

    def pool(value):
        return (
            value.reshape(value.shape[0], frames, h // ph, ph, w // pw, pw, -1)
            .mean((3, 5))
            .flatten(1, 3)
        )

    tokens = pool(packed.index_select(1, indices).float())
    pos = pool(positions.unsqueeze(0).float())[0]
    count = tokens.shape[1]
    return JointFeatures(
        tokens,
        FeatureMetadata(
            torch.full((count,), VIDEO, device=packed.device, dtype=torch.long),
            pos,
            torch.ones(count, device=packed.device, dtype=torch.bool),
        ),
    )


class H3TeacherFeatures:
    def __init__(self, teacher, options):
        self.teacher = teacher
        self.options = options

    def noise(self, clean):
        if not self.options["representation_noise_enabled"]:
            return None
        return broadcast_sp_tensor(torch.randn_like(clean, dtype=torch.float32))

    def __call__(self, clean, inputs, *, noise=None):
        t = float(self.options["representation_time"])
        if self.options["representation_noise_enabled"]:
            if noise is None or noise.shape != clean.shape:
                raise ValueError("noisy teacher representation requires paired noise")
            clean = t * clean.float() + (1 - t) * noise
        elif noise is not None:
            raise ValueError("representation noise supplied while disabled")
        from .nextgan_pooling import H3FeaturePool

        # Inputs are unique to this T/G pair. Cache immutable layout/metadata
        # within them; never retain model outputs or autograd graphs here.
        if not hasattr(inputs, "layouts"):
            inputs.layouts = {}
        key = ("nextgan_R", tuple(self.options["spatial_pool"]), str(clean.device))
        if key not in inputs.layouts:
            source_layout = build_stage0p5_layout(
                inputs.text_tags.cpu(),
                47,
                inputs.latent_height,
                inputs.latent_width,
                inputs.audio_rows.shape[1] // 2,
            )
            plan = H3FeaturePool(source_layout, self.options["spatial_pool"], device=clean.device)
            inputs.layouts[key] = (plan.layout, plan)
        layout, plan = inputs.layouts[key]
        pool_first = self.options["pool_before_gather"]
        times, indices = build_row_timesteps(
            layout,
            clean.new_tensor(t),
            inputs.audio_timestep,
            condition_video_timestep=inputs.keyframe_timestep,
            device=clean.device,
        )
        frame_ids = layout.camera_frame_ids.clone()
        frame_ids[layout.num_condition_video_rows :] += 1
        captured = self.teacher(
            hidden_states=torch.cat((inputs.anchor_rows, patchify_video(clean)), 1),
            audio_hidden_states=inputs.audio_rows,
            encoder_hidden_states=inputs.prompt,
            timestep=times,
            timestep_indices=indices,
            fused_prope=True,
            prope_token_indices=layout.camera_video_indices,
            prope_frame_ids=frame_ids,
            cam_viewmats=inputs.camera_viewmats[:, :48],
            cam_K=inputs.camera_K[:, :48],
            packed_sequence_parallel=inputs.sp_enabled,
            feature_layers=tuple(self.options["feature_layers"]),
            return_dict=False,
            **({"feature_transform": plan} if pool_first else {}),
            **layout.transformer_kwargs(),
        )
        features = [
            JointFeatures(value, plan.metadata)
            if pool_first
            else pool_video_features(value, layout, self.options["spatial_pool"])
            for value in captured
        ]
        # Preserve Native multi-layer semantics: normalize each layer before concatenation.
        if len(features) == 1:
            return features[0]
        tokens = torch.cat(
            [F.normalize(x.tokens, dim=-1) * x.tokens.shape[-1] ** 0.5 for x in features], dim=-1
        )
        return JointFeatures(tokens, features[0].metadata)

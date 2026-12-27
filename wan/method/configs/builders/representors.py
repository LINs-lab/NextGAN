"""Fresh discriminator specifications for the retained encoder combinations."""

from method.configs.pretrained_paths import video_asset_path


def _discriminator(representor):
    return dict(
        representor=representor,
        tracker=dict(
            hidden_dim=768,
            depth=4,
            num_heads=12,
            compute_dtype="bf16",
            context_parallel_backend="ring",
            ring_math_attention=True,
        ),
        params=dict(loss_weight=1.0),
    )


def _dinov3():
    return dict(
        type="dinov3",
        model_path=video_asset_path(
            "representors/DINOv3/dinov3-vitb16-pretrain-lvd1689m/"
            "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        ),
        resize_mode="stretch",
        clip_batch_size=8,
        compute_dtype="bf16",
    )


def make_internvideo_next_dinov3_discriminators():
    """Return InternVideoNext then DINOv3 in the retained checkpoint order."""
    return [
        _discriminator(dict(
            type="internvideo_next",
            model_path=video_asset_path(
                "representors/InternVideo-Next/internvideo_next_base_p14_res224_f16"
            ),
            resize_mode="stretch",
        )),
        _discriminator(_dinov3()),
    ]


def make_dinov3_vjepa2_videomaev2_discriminators():
    """Return the exact three-encoder specifications used by NextGAN 1.3B."""
    return [
        _discriminator(_dinov3()),
        _discriminator(dict(
            type="vjepa2",
            model_path=video_asset_path("representors/V-JEPA-2/vjepa2-vitl-fpc64-256"),
            resize_mode="stretch",
            compute_dtype="bf16",
        )),
        _discriminator(dict(
            type="videomae_v2",
            model_path=video_asset_path(
                "representors/VideoMAE/videomaev2-base-k710-distilled/hf"
            ),
            resize_mode="stretch",
        )),
    ]

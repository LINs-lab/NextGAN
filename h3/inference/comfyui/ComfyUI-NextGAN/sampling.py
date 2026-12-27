"""Fixed-grid RCM re-noise sampling for the FL2VA student."""
import math
import torch

PROFILE = {"profile": "nextgan_rcm_fixed4", "steps": 4, "video_shift": 12.0,
           "audio_shift": 3.0, "intermediate_angles": [1.3, 1.0, 0.6]}


def nextgan_sigmas():
    # Round the shared u in FP32 before applying the video shift, just as in training.
    values = [math.sin(a) / (math.sin(a) + math.cos(a)) for a in PROFILE["intermediate_angles"]]
    u = torch.tensor([1.0, *[s / (12.0 - 11.0 * s) for s in values], 0.0], dtype=torch.float32)
    return 12.0 * u / (1.0 + 11.0 * u)


def fresh_noise(like, generator):
    if getattr(like, "is_nested", False):
        from comfy.nested_tensor import NestedTensor
        return NestedTensor([torch.randn(t.shape, dtype=t.dtype, device=t.device, generator=generator)
                             for t in like.unbind()])
    return torch.randn(like.shape, dtype=like.dtype, device=like.device, generator=generator)


@torch.no_grad()
def sample_nextgan(model, x, sigmas, extra_args=None, callback=None, disable=None):
    expected = nextgan_sigmas().to(sigmas.device)
    if sigmas.shape != expected.shape or not torch.equal(sigmas.float(), expected):
        raise ValueError("Use NextGAN RCM Sigmas: this checkpoint requires its fixed four-step grid")
    extra_args = dict(extra_args or {})
    if extra_args.get("seed") is None:
        raise ValueError("NextGAN sampling requires a seed (connect RandomNoise)")
    # KSAMPLER passes KSamplerX0Inpaint -> CFGGuider -> BaseModel, not BaseModel directly.
    inner = model
    for _ in range(4):
        if inner is None or hasattr(inner, "model_sampling"):
            break
        inner = getattr(inner, "inner_model", None)
    if inner is not None and hasattr(inner, "model_sampling"):
        sampling = inner.model_sampling
        if sampling.shift != 12.0 or sampling.audio_shift != 3.0 or sampling.noise_scale != 1.0:
            raise ValueError("NextGAN requires video/audio shifts 12/3 and unit noise; use the NextGAN loader")
    generator = torch.Generator(device=x.device).manual_seed(int(extra_args["seed"]))
    batch_sigma = x.new_ones([x.shape[0]])
    for i in range(4):
        clean = model(x, sigmas[i] * batch_sigma, **extra_args)
        if callback:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": clean})
        if i == 3:
            return clean
        s = sigmas[i + 1]
        # ComfyUI's ModelSamplingAV carries audio onto the video schedule.
        x = clean * (1.0 - s) + fresh_noise(clean, generator) * s

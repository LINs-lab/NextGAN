"""Strict NextGAN H3 LoRA loader and the trained fixed-grid sampler."""
import json
import math

import torch
from safetensors import safe_open

import folder_paths
import comfy.lora
import comfy.model_base
import comfy.model_sampling
import comfy.samplers
from .sampling import PROFILE, nextgan_sigmas, sample_nextgan


class NextGANH3LoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "lora_name": (folder_paths.get_filename_list("loras"),)}}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "load_report")
    FUNCTION = "load"
    CATEGORY = "NextGAN"
    DESCRIPTION = "Load the FL2VA EMA student at strength 1 and configure its video/audio shifts 12/3. Select a FL2VA base."

    @classmethod
    def IS_CHANGED(cls, model, lora_name):
        from pathlib import Path
        p = Path(folder_paths.get_full_path_or_raise("loras", lora_name))
        stat = p.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    def load(self, model, lora_name):
        if not isinstance(model.model, comfy.model_base.MiniMaxH3):
            raise ValueError("NextGAN FL2VA requires a MiniMax H3 base model")
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        with safe_open(path, framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            if (meta.get("nextgan_format") != "comfyui_h3_lora_v1"
                    or meta.get("converted_layout") != "comfyui_minimax_h3"
                    or meta.get("variant") != "fl2va" or meta.get("weights") != "ema"
                    or json.loads(meta.get("sampling", "{}")) != PROFILE):
                raise ValueError("Select a converted NextGAN FL2VA EMA file with the fixed4 sampling profile")
            blocks, rank, alpha = int(meta["block_count"]), int(meta["lora_rank"]), float(meta["lora_alpha"])
            if (blocks != len(model.model.diffusion_model.blocks) or rank <= 0
                    or not math.isfinite(alpha) or alpha <= 0):
                raise ValueError("NextGAN block count/rank/alpha does not match the H3 base")
            keys = set()
            key_map, tensors = {}, {}
            for i in range(blocks):
                for tail in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                    name = f"diffusion_model.blocks.{i}.{tail}"
                    akey, bkey, skey = (name + suffix for suffix in (".lora_A.weight", ".lora_B.weight", ".alpha"))
                    keys.update((akey, bkey, skey))
                    a, b, scale = (handle.get_tensor(k) for k in (akey, bkey, skey))
                    r, s = (3 * rank, 3 * alpha) if tail == "attn.qkv_proj" else (rank, alpha)
                    weight = model.model.get_submodule(name).weight
                    if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != r or b.shape[1] != r
                            or (b.shape[0], a.shape[1]) != tuple(weight.shape)
                            or scale.numel() != 1 or scale.item() != float(torch.tensor(s))
                            or any(not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in (a, b, scale))):
                        raise ValueError(f"Invalid NextGAN adapter shape/scale/value: {name}")
                    tensors.update({akey: a, bkey: b, skey: scale})
                    key_map[name] = name + ".weight"
            if set(handle.keys()) != keys:
                raise ValueError("NextGAN contains missing or unsupported adapter keys")
        patches = comfy.lora.load_lora(tensors, key_map)
        if set(patches) != set(key_map.values()):
            raise ValueError("ComfyUI did not recognize every NextGAN projection")
        result = model.clone()
        if set(result.add_patches(patches, strength_patch=1.0)) != set(patches):
            raise ValueError("ComfyUI did not attach every NextGAN projection")

        class NextGANModelSampling(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        sampling = NextGANModelSampling(model.model.model_config)
        sampling.set_parameters(shift=12.0, audio_shift=3.0)
        sampling.set_noise_scale(1.0)
        result.add_object_patch("model_sampling", sampling)
        options = result.model_options["transformer_options"] = result.model_options.get("transformer_options", {}).copy()
        options.update(minimax_h3_sigma_shift_video=12.0, minimax_h3_sigma_shift_audio=3.0)
        report = f"FL2VA EMA G{meta['generator_updates']}: {len(patches)} projections; strength=1; shifts=12/3; fixed4 RCM"
        return result, report


class NextGANRCMSigmas:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get_sigmas"
    CATEGORY = "NextGAN"

    def get_sigmas(self):
        return (nextgan_sigmas(),)


class NextGANRCMSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get_sampler"
    CATEGORY = "NextGAN"

    def get_sampler(self):
        return (comfy.samplers.KSAMPLER(sample_nextgan),)


NODE_CLASS_MAPPINGS = {"NextGANH3LoraLoader": NextGANH3LoraLoader,
                       "NextGANRCMSigmas": NextGANRCMSigmas, "NextGANRCMSampler": NextGANRCMSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"NextGANH3LoraLoader": "NextGAN FL2VA Loader",
                             "NextGANRCMSigmas": "NextGAN RCM Sigmas (4 steps)",
                             "NextGANRCMSampler": "NextGAN RCM Sampler (re-noise)"}

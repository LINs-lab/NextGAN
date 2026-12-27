"""Block-level features and LoRA selection for Diffusers' MiniMax-H3."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel,
)
from torch.utils.checkpoint import checkpoint

from nextgan.lora import LoRALinear, _initial_adapter_tensor, install_lora

_adapter = ContextVar("fl2va_adapter", default="base")


class _Projection(LoRALinear):
    def forward(self, input):
        return super().forward(input, adapter_mode=_adapter.get())


@dataclass
class Output:
    sample: torch.Tensor | None
    audio_sample: torch.Tensor | None
    features: dict


class Transformer(MiniMaxH3Transformer3DModel):
    """Use the public H3 modules and state-dict names for both G and R."""

    def install_adapters(self, rank, alpha, seed):
        targets = install_lora(self, rank=rank, alpha=alpha, linear_type=_Projection)
        for name in targets:
            layer = self.get_submodule(name)
            for key in ("lora_A", "lora_B"):
                shape = getattr(layer, key)
                initial = _initial_adapter_tensor(f"transformer.{name}.{key}", shape.float(), seed)
                setattr(layer, key, torch.nn.Parameter(initial.to(shape.device)))
        return targets

    def forward(
        self,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
        *,
        adapter_mode="student",
        feature_layers=(),
        features_only=False,
        return_dict=True,
    ):
        def project(module, values):
            return module(values.to(next(module.parameters()).dtype))

        text = self.token_refiner(project(self.context_embedder, encoder_hidden_states))
        packed = text.new_zeros((text.shape[0], position_ids.shape[0], text.shape[-1]))
        for indices, values in (
            (text_indices, text),
            (video_indices, project(self.proj_in, hidden_states)),
            (audio_indices, project(self.audio_proj_in, audio_hidden_states)),
        ):
            packed = packed.index_copy(1, indices, values.to(text.dtype))
        temb = project(self.time_embedder, self.time_proj(timestep))
        modulation = timestep_indices * 3 + token_tags
        rotary = self.rope(position_ids)
        features = {}
        for index, block in enumerate(self.transformer_blocks):

            def apply_block(rows, module=block):
                token = _adapter.set(adapter_mode)
                try:
                    return module(rows, temb, modulation, rotary)
                finally:
                    _adapter.reset(token)

            if self.gradient_checkpointing and torch.is_grad_enabled():
                packed = checkpoint(apply_block, packed, use_reentrant=False)
            else:
                packed = apply_block(packed)
            if index in feature_layers:
                features[index] = packed
                if features_only and len(features) == len(feature_layers):
                    return Output(None, None, features)
        if features_only:
            raise ValueError(f"Unavailable H3 block requested: {feature_layers}")
        final = self.norm_out(packed, temb, timestep_indices)
        return Output(
            project(self.proj_out, final.index_select(1, video_indices)),
            project(self.audio_proj_out, final.index_select(1, audio_indices)),
            features,
        )


def forward_inputs(batch, video, audio, t_video, t_audio, condition_t, *, modality_mode):
    vi, ai = batch["video_indices"], batch["audio_indices"]
    cv, ca = int(batch["num_condition_video_rows"]), int(batch["num_condition_audio_rows"])
    if ca:
        raise ValueError("FL2VA accepts image keyframes and no audio reference")
    layout = {
        key: batch[key]
        for key in ("token_tags", "position_ids", "video_indices", "audio_indices", "text_indices")
    }
    device = video.device
    if modality_mode == "video_only_placeholder":
        audio, t_audio = torch.zeros_like(audio), 1.0
    times = torch.stack(
        [
            torch.as_tensor(t, device=device, dtype=torch.float32).reshape(())
            for t in (t_video, t_audio, condition_t)
        ]
    )
    times[2] = torch.maximum(times[0], times[2])
    times, lookup = torch.unique(times, sorted=True, return_inverse=True)
    indices = torch.zeros_like(layout["token_tags"], dtype=torch.long) + lookup[0]
    indices[ai] = lookup[1]
    indices[vi[:cv]] = lookup[2]
    return dict(
        **layout,
        hidden_states=torch.cat([batch["condition_video_rows"], video], dim=1),
        audio_hidden_states=audio,
        encoder_hidden_states=batch["prompt_embeds"],
        timestep=times,
        timestep_indices=indices,
    )


def prepare_condition(batch, *, generator, condition_t, patch_size=None):
    condition = batch["condition_video_rows"].float()
    noise = torch.randn(condition.shape, device=condition.device, generator=generator)
    return {**batch, "condition_video_rows": condition_t * condition + (1 - condition_t) * noise}


def target_outputs(output, batch):
    return (
        output.sample[:, int(batch["num_condition_video_rows"]) :],
        output.audio_sample[:, int(batch["num_condition_audio_rows"]) :],
    )


class Flash4:
    """Full packed self-attention using the installed flash-attn-4 wheel."""

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        from diffusers.models.transformers.transformer_minimax_h3 import (
            _apply_rotary_emb,
        )
        from flash_attn.cute import flash_attn_func

        if attention_mask is not None:
            raise ValueError("FL2VA uses one unpadded attention document per GPU")
        if attn.fused_projections:
            projections = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            projections = (attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states))
        q, k, v = [p.unflatten(-1, (attn.heads, -1)) for p in projections]
        q, k = attn.norm_q(q), attn.norm_k(k)
        if rotary_emb is not None:
            q, k = _apply_rotary_emb(q, *rotary_emb), _apply_rotary_emb(k, *rotary_emb)
        result = flash_attn_func(q.to(v.dtype), k.to(v.dtype), v, causal=False)
        rows = result[0] if isinstance(result, tuple) else result
        return attn.to_out[1](attn.to_out[0](rows.flatten(-2)))

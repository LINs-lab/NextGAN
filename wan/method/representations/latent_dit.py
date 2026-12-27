"""Latent-space representor backed by a shared Wan DiT.

Unlike the legacy video representors, this adapter consumes Wan latents
directly.  It intentionally owns no copy (or registered reference) to the
Wan network: callers pass the model so its base weights can be shared with the
student while LoRA residuals are disabled for the teacher pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager

import torch
from torch import nn

from method.backbones.lora import lora_disabled
from method.runtime.context_parallel import cat_outputs_cp, cat_outputs_cp_with_grad


@contextmanager
def _uncheckpointed_forward(model: nn.Module):
    """Temporarily bypass Wan block checkpoint wrappers for the teacher pass."""
    wrappers = [
        module
        for module in model.modules()
        if hasattr(module, "_checkpoint_wrapped_module")
        and hasattr(module, "_checkpoint_enabled")
    ]
    states = [module._checkpoint_enabled for module in wrappers]
    for module in wrappers:
        module._checkpoint_enabled = False
    try:
        yield
    finally:
        for module, state in zip(wrappers, states):
            module._checkpoint_enabled = state


def validate_latent_layers(layers: Sequence[int]) -> tuple[int]:
    """Normalize the one Wan block selected by a representation field."""
    try:
        if isinstance(layers, (str, bytes)):
            raise ValueError("expected a sequence of block indices")
        normalized_layers = tuple(int(layer) for layer in layers)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("layers must contain exactly one DiT block index") from exc
    if len(normalized_layers) != 1:
        raise ValueError("layers must contain exactly one DiT block index")
    if normalized_layers[0] < 0:
        raise ValueError(f"layers must be non-negative, got {normalized_layers}")
    return normalized_layers


class LatentDiTRepresentor(nn.Module):
    """Extract selected pre-head Wan hidden states.

    The default selects the 12th transformer block (Python index 11).  The
    returned tensor follows the legacy representor contract ``[B,N,D]`` so
    existing energy trackers and GAN losses retain their token interface.
    Feature inputs use paired RF noise with uniform Wan times in [0, 1000].
    """

    input_domain = "latent"

    def __init__(
        self,
        layers: Sequence[int] = (11,),
        feat_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.layers = validate_latent_layers(layers)
        self.feat_dim = int(feat_dim) if feat_dim is not None else 0
        # Latent-DiT deliberately owns no parameters because it reuses the
        # shared Wan model. Keep a zero-sized non-persistent buffer so generic
        # discriminator code can still infer the target device before the
        # shared model is bound (and place the trainable tracker on CUDA).
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self._bound_model = None

    @property
    def feature_input_signature(self):
        """Only fields with identical input policies may share one Wan pass."""
        return ("noisy", (0.0, 1000.0), 1.0)

    def _sample_noise_time(self, latent, generator=None):
        return 1000.0 * torch.rand(
            (latent.shape[0], 1), device=latent.device,
            dtype=torch.float32, generator=generator,
        )

    def sample_noise_timesteps(self, model, latent):
        """Draw one CP-consistent time per real/fake pair before extraction."""
        generator = None
        group = getattr(model, "_cp_group", None)
        if group is not None and group.size() > 1:
            seed = torch.randint(0, torch.iinfo(torch.int64).max, (),
                                 device=latent.device, dtype=torch.int64)
            source = min(torch.distributed.get_process_group_ranks(group))
            torch.distributed.broadcast(seed, src=source, group=group)
            generator = torch.Generator(device=latent.device).manual_seed(int(seed.item()))
        return self._sample_noise_time(latent, generator)

    def _prepare_feature_input(
        self, model: nn.Module, latent: torch.Tensor, timestep: torch.Tensor | None,
        feature_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # CP ranks hold the same full latent before Wan shards its tokens.
        # Synchronize a seed rather than broadcasting the large noise tensor.
        generator = None
        cp_group = getattr(model, "_cp_group", None)
        if cp_group is not None and cp_group.size() > 1:
            seed = torch.randint(
                0, torch.iinfo(torch.int64).max, (),
                device=latent.device, dtype=torch.int64,
            )
            source = min(torch.distributed.get_process_group_ranks(cp_group))
            torch.distributed.broadcast(seed, src=source, group=cp_group)
            generator = torch.Generator(device=latent.device)
            generator.manual_seed(int(seed.item()))
        if timestep is None:
            timestep = self._sample_noise_time(latent, generator)
        else:
            timestep = timestep.to(
                device=latent.device, dtype=torch.float32,
            ).reshape(-1, 1)
            if timestep.shape != (latent.shape[0], 1):
                raise ValueError("noisy feature timestep must have one value per sample")
            valid_time = torch.isfinite(timestep) & (timestep >= 0) & (timestep <= 1000)
            if not bool(valid_time.all()):
                raise ValueError("noisy feature timestep must satisfy 0 <= t <= 1000")
            if generator is not None:
                # Explicit times must also agree across CP ranks.
                timestep = timestep.clone()
                torch.distributed.broadcast(timestep, src=source, group=cp_group)
        if feature_noise is None:
            noise = torch.randn(
                latent.shape, device=latent.device, dtype=latent.dtype, generator=generator,
            )
        else:
            if feature_noise.shape != latent.shape or feature_noise.device != latent.device:
                raise ValueError("shared feature noise must match latent shape and device")
            # A common FP32 draw also couples BF16 real and FP32 rollout inputs.
            noise = feature_noise.detach().float()
            latent = latent.float()
        strength = (timestep / 1000).to(latent.dtype).reshape(
            (-1,) + (1,) * (latent.ndim - 1)
        )
        return (1 - strength) * latent + strength * noise, timestep

    def bind_model(self, model: nn.Module) -> None:
        """Infer feature metadata without registering ``model`` as a child."""
        dim = getattr(model, "dim", None)
        if dim is None:
            raise ValueError("latent DiT representor could not infer model.dim")
        dim = int(dim)
        if self.feat_dim and self.feat_dim != dim:
            raise ValueError(
                f"configured feat_dim={self.feat_dim} does not match DiT dim={dim}"
            )
        self.feat_dim = dim
        max_layers = int(getattr(model, "num_layers", max(self.layers) + 1))
        if self.layers[-1] >= max_layers:
            raise ValueError(
                f"layers={self.layers} exceed DiT depth={max_layers}"
            )
        # Kept as a plain attribute deliberately; assigning an nn.Module would
        # register the shared Wan network a second time and confuse FSDP/DCP.
        object.__setattr__(self, "_bound_model", model)

    def token_grid_shape(self, latent: torch.Tensor) -> tuple[int, int, int]:
        model = self._bound_model
        if model is None:
            raise RuntimeError("latent DiT representor is not bound to a Wan model")
        kt, kh, kw = tuple(int(value) for value in model.patch_size)
        _, _, t, h, w = latent.shape
        if t % kt or h % kh or w % kw:
            raise ValueError(
                f"latent shape {tuple(latent.shape)} is not divisible by DiT patch "
                f"size {(kt, kh, kw)}"
            )
        return t // kt, h // kh, w // kw

    def extract_latent_tokens(
        self,
        model: nn.Module,
        latent: torch.Tensor,
        text_emb: torch.Tensor,
        *,
        timestep: torch.Tensor | None = None,
        feature_noise: torch.Tensor | None = None,
        projected_context: torch.Tensor | None = None,
        requires_grad: bool,
        gather_context_parallel: bool = True,
    ) -> torch.Tensor:
        """Run the shared base-only DiT for this field's selected hidden state."""
        (layer,) = validate_latent_layers(self.layers)
        features = self.extract_latent_tokens_for_layers(
            model,
            latent,
            text_emb,
            timestep=timestep,
            feature_noise=feature_noise,
            projected_context=projected_context,
            requires_grad=requires_grad,
            gather_context_parallel=gather_context_parallel,
            layers=self.layers,
        )
        return features[layer]

    def extract_latent_tokens_for_layers(
        self,
        model: nn.Module,
        latent: torch.Tensor,
        text_emb: torch.Tensor,
        *,
        layers: Sequence[int],
        timestep: torch.Tensor | None = None,
        feature_noise: torch.Tensor | None = None,
        projected_context: torch.Tensor | None = None,
        requires_grad: bool,
        gather_context_parallel: bool = True,
    ) -> dict[int, torch.Tensor]:
        """Extract several Wan block features with one shared teacher pass.

        This is important when multiple independent trackers tap the same
        frozen Wan model: running ``forward_features`` once per tracker would
        duplicate the full DiT graph and create a large memory/compute spike.
        The returned tensors remain separate so each tracker still receives
        its own layer-specific representation.
        """
        layers = tuple(sorted({int(layer) for layer in layers}))
        if not layers:
            raise ValueError("layers must contain at least one block index")
        if self.feat_dim == 0:
            self.bind_model(model)
        elif int(getattr(model, "dim", self.feat_dim)) != self.feat_dim:
            raise ValueError("latent representor and Wan model feature dims differ")
        max_layers = int(getattr(model, "num_layers", max(layers) + 1))
        if layers[0] < 0 or layers[-1] >= max_layers:
            raise ValueError(f"layers={layers} exceed DiT depth={max_layers}")
        context = (
            torch.enable_grad()
            if requires_grad and torch.is_grad_enabled()
            else torch.no_grad()
        )
        # The differentiable Wan rollout can return FP32 latents (its solver
        # intentionally promotes intermediate arithmetic), while the frozen
        # DiT weights are BF16. Match the input projection dtype locally so the
        # teacher accepts both clean BF16 latents and FP32 fake latents without
        # changing the rollout tensor used by the generator path.
        patch_weight = getattr(getattr(model, "patch_embedding", None), "weight", None)
        # Checkpoint replay happens after this context exits.  If Wan's wrappers
        # remained enabled, that replay would observe LoRA restored to its
        # student state and differentiate a different function from the frozen
        # base-only teacher used in the forward.  Bypass those wrappers for the
        # teacher pass so forward and input VJP use the same shared base model.
        forward_kwargs = dict(
            crossattn_emb=text_emb,
            skip_cp_input_broadcast=True,
        )
        if projected_context is not None:
            forward_kwargs["context_B_L_D"] = projected_context
        with lora_disabled(model), _uncheckpointed_forward(model), context:
            feature_latent, feature_timestep = self._prepare_feature_input(
                model, latent, timestep, feature_noise,
            )
            if patch_weight is not None and feature_latent.dtype != patch_weight.dtype:
                feature_latent = feature_latent.to(dtype=patch_weight.dtype)
            forward_kwargs["x_B_C_T_H_W"] = feature_latent
            forward_kwargs["timesteps_B_T"] = feature_timestep
            features = model.forward_features(
                **forward_kwargs,
                return_layers=layers,
            )
        missing = [layer for layer in layers if layer not in features]
        if missing:
            raise RuntimeError(f"Wan forward_features omitted layers {missing}")
        gathered = {}
        for layer in layers:
            value = features[layer]
            if value.ndim != 3 or value.shape[-1] != self.feat_dim:
                raise RuntimeError(
                    f"DiT layer {layer} returned {tuple(value.shape)}, expected "
                    f"[B,N,{self.feat_dim}]"
                )
            # Wan keeps sequence shards local under context parallel. Gather
            # each selected layer independently; the tracker inputs stay
            # layer-specific while the expensive DiT traversal is shared.
            cp_group = getattr(model, "_cp_group", None)
            if gather_context_parallel and cp_group is not None and cp_group.size() > 1:
                gather = (
                    cat_outputs_cp_with_grad
                    if value.requires_grad
                    else cat_outputs_cp
                )
                value = gather(value, seq_dim=1, cp_group=cp_group)
            gathered[layer] = value
        return gathered

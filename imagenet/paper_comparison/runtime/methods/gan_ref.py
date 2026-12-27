"""Scalar-potential and vector-critic objectives for the ImageNet comparison."""
import copy
import math
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from methods.tracker_ref import ScatteringTracker
from methods.spectral_norm import freeze_spectral_norm_updates


def _freeze(module):
    for param in module.parameters():
        param.requires_grad_(False)
    module.eval()
    return module


def _distributed_mean(x):
    if not (dist.is_available() and dist.is_initialized()):
        return x
    x = x.clone()
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x.div_(dist.get_world_size())


@contextmanager
def _freeze_parameters(module):
    params = list(module.parameters())
    states = [param.requires_grad for param in params]
    for param in params:
        param.requires_grad_(False)
    try:
        yield
    finally:
        for param, state in zip(params, states):
            param.requires_grad_(state)


class RepresentationDiscriminator(nn.Module):
    def __init__(
        self,
        representor,
        num_classes,
        tracker=None,
        ema_beta=0.999,
        loss_weight=1.0,
    ):
        super().__init__()
        self.representor = representor
        self.loss_weight = float(loss_weight)
        self.beta = float(ema_beta)
        tracker_params = {} if tracker is None else dict(tracker)
        tracker_params.setdefault("output_mode", "potential")
        if tracker_params["output_mode"] not in ("potential", "field"):
            raise ValueError(
                "GAN representation discriminators require output_mode='potential' or 'field'"
            )
        self.tracker = ScatteringTracker(num_classes, feat_dim=representor.feat_dim, **tracker_params)
        self.register_buffer("mu_ema", torch.zeros(representor.feat_dim))
        self.register_buffer("x2_ema", torch.zeros(representor.feat_dim))
        self.register_buffer("_ema_inited", torch.zeros(1, dtype=torch.bool))

    def _feature_tokens(self, image, requires_grad):
        with torch.set_grad_enabled(requires_grad):
            featmap = self.representor.extract_featmap(image)
            batch, channels, height, width = featmap.shape
            return featmap.permute(0, 2, 3, 1).reshape(batch, height * width, channels)

    def _normalize(self, tokens, update_stats):
        if update_stats:
            mu_new = _distributed_mean(tokens.mean(dim=(0, 1)).detach().float())
            x2_new = _distributed_mean((tokens**2).mean(dim=(0, 1)).detach().float())
            if not bool(self._ema_inited.item()):
                self.mu_ema.copy_(mu_new)
                self.x2_ema.copy_(x2_new)
                self._ema_inited.fill_(True)
            else:
                self.mu_ema.lerp_(mu_new, 1.0 - self.beta)
                self.x2_ema.lerp_(x2_new, 1.0 - self.beta)
        channels = tokens.shape[-1]
        std = torch.sqrt(torch.clamp(self.x2_ema - self.mu_ema.square(), min=1e-5))
        normalized = (tokens - self.mu_ema.view(1, 1, channels)) / std.view(
            1, 1, channels
        )
        return F.normalize(normalized, p=2, dim=-1) * math.sqrt(channels)

    def energy(self, image, y, t, requires_image_grad, update_stats=False):
        tokens = self._feature_tokens(image, requires_grad=requires_image_grad)
        tokens = self._normalize(tokens, update_stats=update_stats)
        return self.tracker(y, tokens, t)

    def tokens(self, image, y, t, requires_image_grad, update_stats=False):
        tokens = self._feature_tokens(image, requires_grad=requires_image_grad)
        return self._normalize(tokens, update_stats=update_stats)

    def energy_from_tokens(self, tokens, y, t):
        return self.tracker(y, tokens, t)


class GAN(nn.Module):
    def __init__(
        self,
        generator,
        discriminators,
        gen_lr,
        discriminator_lr,
        ema_decay,
        t_sampling,
        noise_scale=1.0,
        gen_betas=(0.9, 0.999),
        discriminator_betas=(0.9, 0.999),
        grad_accum_steps=1,
        critic_steps=1,
        loss_mode="field_mse",
        grad_penalty_norm="sum",
        field_interpolation="random",
    ):
        super().__init__()
        if grad_penalty_norm != "sum" or field_interpolation != "random":
            raise ValueError("The four paper configs use random interpolation and summed feature norms")
        if not discriminators:
            raise ValueError("GAN requires at least one representation discriminator")
        if not isinstance(t_sampling, (list, tuple)):
            raise TypeError(
                "t_sampling must be a list: [] for uniform or values for choice sampling"
            )
        valid_loss_modes = ('field_mse', 'field_mse_full_payoff', 'field_vector_raw', 'field_vector_full_payoff')
        if loss_mode not in valid_loss_modes:
            raise ValueError(
                f"loss_mode must be one of {valid_loss_modes}, got {loss_mode!r}"
            )
        self.loss_mode = loss_mode
        expected = "field" if loss_mode.startswith("field_vector") else "potential"
        if any(d.tracker.output_mode != expected for d in discriminators):
            raise ValueError(f"{loss_mode} requires a tracker with {expected} output")
        self.generator = generator
        self.matchers = nn.ModuleList(discriminators)
        self.t_sampling = tuple(float(value) for value in t_sampling)
        self.noise_scale = float(noise_scale)
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.critic_steps = max(1, int(critic_steps))
        gen_lr = float(gen_lr)
        discriminator_lr = float(discriminator_lr)
        if gen_lr <= 0 or discriminator_lr <= 0:
            raise ValueError("gen_lr and discriminator_lr must be positive")
        self._accum_count = 0
        self.generator_optimizer = torch.optim.AdamW(
            [param for param in generator.backbone.parameters() if param.requires_grad],
            lr=gen_lr,
            betas=tuple(float(value) for value in gen_betas),
        )
        discriminator_params = [
            param
            for discriminator in self.matchers
            for param in discriminator.tracker.parameters()
        ]
        self.discriminator_optimizer = torch.optim.AdamW(
            discriminator_params,
            lr=discriminator_lr,
            betas=tuple(float(value) for value in discriminator_betas),
            weight_decay=0.0,
        )
        self.ema_decay = float(ema_decay)
        self._eval_generator = _freeze(copy.deepcopy(generator))

    def _sample_time(self, real_x):
        if not self.t_sampling:
            return torch.rand(real_x.shape[0], device=real_x.device, dtype=real_x.dtype)
        choices = real_x.new_tensor(self.t_sampling)
        return choices[
            torch.randint(choices.numel(), (real_x.shape[0],), device=real_x.device)
        ]

    def _ema_update(self):
        with torch.no_grad():
            ema_params = dict(self._eval_generator.named_parameters())
            for name, param in self.generator.named_parameters():
                key = name.replace("backbone.module.", "backbone.")
                if key in ema_params and param.requires_grad:
                    ema_params[key].mul_(self.ema_decay).add_(
                        param.detach(), alpha=1.0 - self.ema_decay
                    )

    def _field_mse_accumulation_scale(self):
        accumulation = self.grad_accum_steps
        critics = self.critic_steps
        if critics >= accumulation:
            return 1.0
        position = (self._accum_count - 1) % accumulation
        updates_before = (position * critics) // accumulation
        start = (updates_before * accumulation + critics - 1) // critics
        end = ((updates_before + 1) * accumulation + critics - 1) // critics
        return 1.0 / (end - start)

    def _step_field_mse(self, real_img, fake_img, real_y, t, critic_updates):
        discriminator_loss = real_img.new_tensor(0.0)
        generator_loss = real_img.new_tensor(0.0)
        logs = {}
        d_forwards = max(1, critic_updates)
        cached_tokens = [None] * len(self.matchers)

        for critic_step in range(d_forwards):
            discriminator_loss = real_img.new_tensor(0.0)
            discriminator_objective = real_img.new_tensor(0.0)
            for index, discriminator in enumerate(self.matchers):
                if critic_step == 0:
                    real_tokens = discriminator._feature_tokens(
                        real_img, requires_grad=False
                    )
                    real_tokens = discriminator._normalize(
                        real_tokens, update_stats=True
                    )
                    fake_tokens_det = discriminator._feature_tokens(
                        fake_img.detach(), requires_grad=False
                    )
                    fake_tokens_det = discriminator._normalize(
                        fake_tokens_det, update_stats=False
                    )
                    cached_tokens[index] = (real_tokens, fake_tokens_det)
                else:
                    real_tokens, fake_tokens_det = cached_tokens[index]

                displacement = real_tokens - fake_tokens_det
                batch = real_tokens.shape[0]
                alpha = torch.rand(
                    batch,
                    1,
                    1,
                    device=real_tokens.device,
                    dtype=real_tokens.dtype,
                )
                h_alpha = (
                    alpha * real_tokens + (1.0 - alpha) * fake_tokens_det
                ).detach().requires_grad_(True)
                potential = discriminator.tracker(real_y, h_alpha, t)
                field = torch.autograd.grad(potential.sum(), h_alpha, create_graph=True, retain_graph=True)[0]
                target = displacement
                residual = field - target
                field_loss = 0.5 * residual.square().flatten(1).sum(dim=1).mean()
                discriminator_loss = (
                    discriminator_loss
                    + field_loss * discriminator.loss_weight
                )
                discriminator_objective = (
                    discriminator_objective
                    + field_loss.detach() * discriminator.loss_weight
                )

                suffix = f"_{index}" if len(self.matchers) > 1 else ""
                logs[f"field_mse{suffix}"] = field_loss.detach()
                logs[f"field_rms{suffix}"] = (
                    field.detach().square().mean().sqrt()
                )
                logs[f"field_target_rms{suffix}"] = (
                    target.detach().square().mean().sqrt()
                )
                logs[f"field_residual_rms{suffix}"] = (
                    residual.detach().square().mean().sqrt()
                )

            d_loss_scale = self._field_mse_accumulation_scale()
            (discriminator_loss * d_loss_scale).backward()
            if critic_updates > 0:
                self.discriminator_optimizer.step()
                self.discriminator_optimizer.zero_grad(set_to_none=True)

        with _freeze_parameters(self.matchers):
            for index, discriminator in enumerate(self.matchers):
                fake_tokens_live = discriminator._feature_tokens(
                    fake_img, requires_grad=True
                )
                fake_tokens_live = discriminator._normalize(
                    fake_tokens_live, update_stats=False
                )
                u_p_live = discriminator.tracker(real_y, fake_tokens_live, t)
                generator_loss = generator_loss + (
                    -u_p_live.mean() * discriminator.loss_weight
                )
                if self.loss_mode == "field_mse_full_payoff":
                    real_tokens = cached_tokens[index][0]
                    alpha = torch.rand(
                        real_tokens.shape[0], 1, 1,
                        device=real_tokens.device, dtype=real_tokens.dtype,
                    )
                    # Do not detach: G changes the penalty's query location.
                    h_alpha_live = (
                        alpha * real_tokens + (1.0 - alpha) * fake_tokens_live
                    )
                    with freeze_spectral_norm_updates(discriminator.tracker):
                        potential_live = discriminator.tracker(
                            real_y, h_alpha_live, t
                        )
                    field_live = torch.autograd.grad(
                        potential_live.sum(), h_alpha_live, create_graph=True,
                    )[0]
                    field_energy = 0.5 * field_live.square().flatten(1).sum(1).mean()
                    generator_loss = (
                        generator_loss - field_energy * discriminator.loss_weight
                    )
                    suffix = f"_{index}" if len(self.matchers) > 1 else ""
                    logs[f"generator_endpoint_loss{suffix}"] = -u_p_live.mean().detach()
                    logs[f"generator_field_energy{suffix}"] = field_energy.detach()
        (generator_loss / self.grad_accum_steps).backward()
        logs["discriminator_loss"] = discriminator_objective.detach()
        logs["generator_loss"] = generator_loss.detach()
        return logs

    def _step_vector(self, real_img, fake_img, real_y, t, critic_updates):
        d_loss = real_img.new_tensor(0.0)
        g_loss = real_img.new_tensor(0.0)
        logs = {}
        d_forwards = max(1, critic_updates)
        cached_tokens = [None] * len(self.matchers)
        for critic_step in range(d_forwards):
            d_loss = real_img.new_tensor(0.0)
            for index, discriminator in enumerate(self.matchers):
                if critic_step == 0:
                    real_tokens = discriminator._feature_tokens(real_img, requires_grad=False)
                    real_tokens = discriminator._normalize(real_tokens, update_stats=True)
                    fake_tokens = discriminator._feature_tokens(fake_img.detach(), requires_grad=False)
                    fake_tokens = discriminator._normalize(fake_tokens, update_stats=False)
                    cached_tokens[index] = (real_tokens, fake_tokens)
                else:
                    real_tokens, fake_tokens = cached_tokens[index]
                alpha = torch.rand(real_tokens.shape[0], 1, 1, device=real_tokens.device, dtype=real_tokens.dtype)
                h_alpha = (alpha * real_tokens + (1.0 - alpha) * fake_tokens).detach()
                field = discriminator.tracker(real_y, h_alpha, t)
                target = real_tokens - fake_tokens
                field_loss = 0.5 * (field - target).pow(2).flatten(1).sum(dim=1).mean()
                d_loss = d_loss + field_loss * discriminator.loss_weight
                suffix = f"_{index}" if len(self.matchers) > 1 else ""
                logs[f"field_mse{suffix}"] = field_loss.detach()
                logs[f"field_rms{suffix}"] = field.detach().square().mean().sqrt()
                logs[f"field_target_rms{suffix}"] = target.detach().square().mean().sqrt()
                logs[f"field_residual_rms{suffix}"] = (field - target).detach().square().mean().sqrt()
            d_scale = 1.0 if critic_updates > 0 else 1.0 / self.grad_accum_steps
            (d_loss * d_scale).backward()
            if critic_updates > 0:
                self.discriminator_optimizer.step()
                self.discriminator_optimizer.zero_grad(set_to_none=True)

        with _freeze_parameters(self.matchers):
            for index, discriminator in enumerate(self.matchers):
                fake_tokens = discriminator._feature_tokens(fake_img, requires_grad=True)
                fake_tokens = discriminator._normalize(fake_tokens, update_stats=False)
                real_tokens, _ = cached_tokens[index]
                alpha = torch.rand(fake_tokens.shape[0], 1, 1,
                                   device=fake_tokens.device, dtype=fake_tokens.dtype)
                query = (1.0 - alpha) * fake_tokens + alpha * real_tokens.detach()
                displacement = real_tokens.detach() - fake_tokens
                field = discriminator.tracker(real_y, query, t)
                if field.shape != displacement.shape:
                    raise ValueError("Vector witness must match feature shape")
                if self.loss_mode == "field_vector_full_payoff":
                    per_discriminator_loss = (
                        field * displacement - 0.5 * field.square()
                    ).flatten(1).sum(1).mean()
                else:
                    residual = (fake_tokens - fake_tokens.detach()) - field.detach()
                    per_discriminator_loss = 0.5 * residual.square().flatten(1).sum(1).mean()
                g_loss = g_loss + per_discriminator_loss * discriminator.loss_weight
        (g_loss / self.grad_accum_steps).backward()
        logs["discriminator_loss"] = d_loss.detach()
        logs["generator_loss"] = g_loss.detach()
        return logs

    def step(self, real_x, real_y):
        # A step can update D several times before updating G. AMP's weight
        # cache does not track optimizer mutations, including when an external
        # runner wraps this call in a cache-enabled autocast context.
        # Preserve the caller's precision while making every forward read the
        # current weights. Keep this invariant at the method boundary.
        device_type = real_x.device.type
        with torch.autocast(
            device_type=device_type,
            enabled=torch.is_autocast_enabled(device_type),
            cache_enabled=False,
        ):
            return self._step_uncached(real_x, real_y)

    def _step_uncached(self, real_x, real_y):
        batch = real_x.shape[0]
        self.generator.train()
        noise = torch.randn_like(real_x) * self.noise_scale
        t = self._sample_time(real_x)
        t_img = t.view(batch, *([1] * (real_x.ndim - 1)))
        generated_x = self.generator(real_x * (1.0 - t_img) + noise * t_img, real_y, t)
        with torch.no_grad():
            real_img = self.generator.to_image(real_x)
        fake_img = self.generator.to_image(generated_x)

        self._accum_count += 1
        micro_position = self._accum_count % self.grad_accum_steps
        if micro_position == 0:
            micro_position = self.grad_accum_steps
        previous_position = micro_position - 1
        previous_target = (
            previous_position * self.critic_steps
        ) // self.grad_accum_steps
        current_target = (micro_position * self.critic_steps) // self.grad_accum_steps
        critic_updates = current_target - previous_target
        step_fn = {
            "field_mse": self._step_field_mse,
            "field_mse_full_payoff": self._step_field_mse,
            "field_vector_raw": self._step_vector,
            "field_vector_full_payoff": self._step_vector,
        }[self.loss_mode]
        logs = step_fn(real_img, fake_img, real_y, t, critic_updates)
        if self._accum_count % self.grad_accum_steps == 0:
            self.generator_optimizer.step()
            self.generator_optimizer.zero_grad(set_to_none=True)
            self._ema_update()
        logs["loss"] = logs["generator_loss"]
        return logs

    @torch.no_grad()
    def sample(self, y, noise):
        self._eval_generator.eval()
        device = next(self._eval_generator.parameters()).device
        x = self._eval_generator(
            noise.to(device) * self.noise_scale,
            y.to(device),
            t=torch.ones(noise.shape[0], device=device),
        )
        return self._eval_generator.to_image(x).float().clamp(0, 1)

    def reset_ema(self):
        self._eval_generator = _freeze(copy.deepcopy(self.generator))

    @property
    def tracker_optimizer(self):
        return self.discriminator_optimizer

    def sync_ema_shadow(self):
        # GAN stores its EMA directly in the registered _eval_generator.
        # load_state_dict already restores it; unlike TBSM there is no
        # separate shadow dictionary to synchronize. Do not overwrite the
        # restored EMA with the online generator.
        pass

    def set_training_step(self, completed_steps):
        self._accum_count = max(0, int(completed_steps))

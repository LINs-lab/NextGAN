"""Shared Wan trajectories, feature-space T/G updates, and generator EMA."""

from dataclasses import dataclass
from contextlib import nullcontext

import torch
import torch.distributed as dist

from method.objectives.nextgan2 import build_nextgan2_matchers
from method.objectives.parameter_ema import TrainableParameterEMA
from method.models.representation_base import WanRepresentationConfig, WanRepresentationModel
from method.training.trainer import OptimizerClosure


@dataclass
class NextGAN2VideoConfig(WanRepresentationConfig):
    generator_ema_beta: float = 0.999

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.generator_ema_beta < 1:
            raise ValueError("generator_ema_beta must be in [0, 1)")
        if self.decoder_pipeline_stages != 1:
            raise ValueError("NextGAN2 requires a single-stage decoder")


class NextGAN2VideoModel(WanRepresentationModel):
    """Each iteration reads A batches, steps T, then replays their G graphs.

    With A=1, G reuses the differentiable feature graph with zero student calls.
    With accumulation, retain only each rollout prefix and recompute its final
    differentiable step in G, avoiding A simultaneous Wan backward graphs.
    """

    training_optimizer_keys = ("tracker", "net")
    shard_representation_trackers = False

    def __init__(self, config):
        # CLI overrides preserve this structured config as a DictConfig. Its
        # fields are available, but dataclass instance methods are not.
        WanRepresentationConfig.__post_init__(config)
        if not 0 <= config.generator_ema_beta < 1:
            raise ValueError("generator_ema_beta must be in [0, 1)")
        if config.decoder_pipeline_stages != 1:
            raise ValueError("NextGAN2 requires a single-stage decoder")
        WanRepresentationModel.__init__(self, config)
        self.generator_ema = TrainableParameterEMA(self.net, config.generator_ema_beta)
        self._trainer_grad_accum_iter = 1
        self._shared_batches = []
        self.register_buffer("nextgan2_version", torch.tensor(2, dtype=torch.int64))

    def on_train_start(self, memory_format=torch.preserve_format):
        super().on_train_start(memory_format)
        # The native lifecycle converts Wan weights to BF16 here, before DCP
        # restoration. Start the fresh shadow from the actual rounded weights.
        self.generator_ema.reset(self.net)

    def on_before_zero_grad(self, optimizer, scheduler, iteration):
        super().on_before_zero_grad(optimizer, scheduler, iteration)
        if optimizer is self.optimizer_dict["net"]:
            self.generator_ema.update(self.net)

    def backward_simulation(self, *args, **kwargs):
        with_grad = kwargs.get("with_grad", args[4] if len(args) > 4 else False)
        context = (
            self.generator_ema.use_weights(self.net)
            if not self.training and not with_grad
            else nullcontext()
        )
        with context:
            return super().backward_simulation(*args, **kwargs)

    @torch.inference_mode()
    def forward(self, *args, **kwargs):
        context = (
            self.generator_ema.use_weights(self.net)
            if not self.training
            else nullcontext()
        )
        with context:
            return super().forward(*args, **kwargs)

    def _initialize_trackers(self):
        super()._initialize_trackers()
        if dist.is_initialized() and dist.get_world_size() > 1:
            for matcher in self.representation_fields:
                for tensor in (
                    *matcher.tracker.parameters(),
                    *matcher.tracker.buffers(),
                ):
                    dist.broadcast(tensor, src=0)

    @torch.no_grad()
    def on_after_backward(self, iteration=0, optimizer_key=None, sync_gradients=True):
        super().on_after_backward(
            iteration, optimizer_key=optimizer_key, sync_gradients=sync_gradients
        )
        if optimizer_key != "tracker" or not sync_gradients:
            return
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        # Full clip tokens are gathered on each CP rank. WORLD mean gives the
        # same mean over DP samples; repeated identical CP copies cancel out.
        bucket, size = [], 0

        def reduce_bucket():
            flat = torch.cat([gradient.flatten() for gradient in bucket])
            dist.all_reduce(flat)
            flat.div_(dist.get_world_size())
            offset = 0
            for gradient in bucket:
                gradient.copy_(
                    flat[offset : offset + gradient.numel()].view_as(gradient)
                )
                offset += gradient.numel()

        for matcher in self.representation_fields:
            for parameter in matcher.tracker.parameters():
                if not parameter.requires_grad:
                    continue
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
                gradient = parameter.grad
                if (
                    bucket
                    and size + gradient.numel() * gradient.element_size() > 32 * 1024**2
                ):
                    reduce_bucket()
                    bucket, size = [], 0
                bucket.append(gradient)
                size += gradient.numel() * gradient.element_size()
        if bucket:
            reduce_bucket()

    def _compute_step(self, *args, **kwargs):
        raise RuntimeError("NextGAN2 requires its shared tracker/generator cycle")

    def _build_representation_fields(self, config, device):
        return build_nextgan2_matchers(config.matchers, device)

    def set_gradient_accumulation_steps(self, steps):
        if type(steps) is not int or steps < 1:
            raise ValueError("gradient accumulation must be a positive integer")
        self._trainer_grad_accum_iter = steps

    def training_iteration_microbatches(self):
        return 2 * self._trainer_grad_accum_iter

    def replay_training_batch(self, grad_accum_iter):
        """Native trainer calls this before advancing its data iterator."""
        accumulation = self._trainer_grad_accum_iter
        if grad_accum_iter < accumulation:
            return None
        index = grad_accum_iter - accumulation
        if len(self._shared_batches) != accumulation or not 0 <= index < accumulation:
            raise RuntimeError("missing shared NextGAN2 accumulation window")
        return self._shared_batches[index]["batch"]

    def training_step_closures(self, data_batch, iteration, *, grad_accum_iter=0):
        accumulation = self._trainer_grad_accum_iter
        if not 0 <= grad_accum_iter < 2 * accumulation:
            raise ValueError("cursor outside NextGAN2 T/G cycle")
        generator_phase = grad_accum_iter >= accumulation

        def closure():
            device_type = data_batch["latents"].device.type
            with torch.autocast(
                device_type=device_type,
                enabled=torch.is_autocast_enabled(device_type),
                dtype=torch.get_autocast_dtype(device_type),
                cache_enabled=False,
            ):
                return self._shared_phase(data_batch, iteration, grad_accum_iter)

        yield OptimizerClosure(
            "generator" if generator_phase else "tracker",
            closure,
            "net" if generator_phase else "tracker",
            accumulation_steps=accumulation,
        )

    def _paired_feature_time(self, real):
        representors = [field.representor for field in self.representation_fields]
        domains = {getattr(rep, "input_domain", "video") for rep in representors}
        if domains == {"video"}:
            # External encoders were trained on clean videos. Only the frozen
            # Wan denoiser uses noisy latents and a matching diffusion time.
            return None
        if domains != {"latent"}:
            raise ValueError("NextGAN2 cannot mix latent and video representors")
        if len({r.feature_input_signature for r in representors}) != 1:
            raise ValueError(
                "paired noise requires identical representor input policies"
            )
        timestep = representors[0].sample_noise_timesteps(self.net, real)
        if timestep is None:
            raise ValueError("NextGAN2 requires shared noisy features")
        return timestep

    def _shared_phase(self, batch, iteration, cursor):
        self.train()
        accumulation = self._trainer_grad_accum_iter
        generator_phase = cursor >= accumulation
        if not generator_phase:
            if cursor == 0:
                if self._shared_batches:
                    raise RuntimeError("previous shared cycle was not completed")
            elif len(self._shared_batches) != cursor:
                raise RuntimeError("shared tracker batches arrived out of order")
            real, condition, uncondition, text, mask = self._prepare_conditioned_batch(
                batch
            )
            steps = self._simulation_steps(iteration)
            retain_graph = accumulation == 1
            rollout = self.backward_simulation(
                condition,
                uncondition,
                real.size(),
                n_steps=steps,
                with_grad=retain_graph,
                initial_noise=self._synchronized_randn_like(real),
                initial_noise_is_synchronized=True,
                randomize_timesteps=True,
                return_artifacts=not retain_graph,
            )
            generated = rollout[0] if retain_graph else rollout.output
            context = self._project_teacher_context(text)
            feature_timestep = self._paired_feature_time(real)
            feature_noise = (
                self._synchronized_randn_like(real.float())
                if feature_timestep is not None else None
            )
            feature_kwargs = dict(
                timestep=feature_timestep, feature_noise=feature_noise
            )
            real_features = self._represent_conditioned(
                real,
                text,
                requires_grad=False,
                projected_context=context,
                **feature_kwargs,
            )
            fake_features = self._represent_conditioned(
                generated,
                text,
                requires_grad=retain_graph,
                projected_context=context,
                **feature_kwargs,
            )
            state = dict(
                batch=batch,
                real=real_features,
                fake=fake_features,
                text=text,
                mask=mask,
                grids=self._representation_grids(real),
                steps=steps,
                feature_timestep=feature_timestep,
                feature_noise=feature_noise,
            )
            if not retain_graph:
                # Feature tensors are used only by this T closure. Cache small
                # latents/prefixes rather than complete feature/decoder graphs.
                state.update(
                    prefix=rollout.pre_final_latent, trajectory=rollout.trajectory
                )
            self._shared_batches.append(state)
        else:
            index = cursor - accumulation
            if len(self._shared_batches) != accumulation:
                raise RuntimeError("G requires a complete shared tracker window")
            state = self._shared_batches[index]
            if batch is not state["batch"]:
                raise RuntimeError("G must replay the same training batch")
            if accumulation > 1:
                real, condition, uncondition, text, mask = (
                    self._prepare_conditioned_batch(batch)
                )
                generated = self.backward_simulation_from_prefix(
                    condition,
                    uncondition,
                    state["prefix"],
                    state["trajectory"],
                ).output
                context = self._project_teacher_context(text)
                feature_kwargs = dict(
                    timestep=state["feature_timestep"],
                    feature_noise=state["feature_noise"],
                )
                state.update(
                    real=self._represent_conditioned(
                        real,
                        text,
                        requires_grad=False,
                        projected_context=context,
                        **feature_kwargs,
                    ),
                    fake=self._represent_conditioned(
                        generated,
                        text,
                        requires_grad=True,
                        projected_context=context,
                        **feature_kwargs,
                    ),
                )

        rng = self._generator(
            batch["latents"].device, self._synchronized_seed(batch["latents"].device)
        )
        loss = state["fake"][0].new_zeros((), dtype=torch.float32)
        metrics = {}
        for index, matcher in enumerate(self.representation_fields):
            if generator_phase:
                compute = matcher.compute_generator_loss
            else:
                matcher.tracker.train()
                compute = matcher.compute_tracker_loss
            value, diagnostics = compute(
                state["real"][index],
                state["fake"][index],
                state["text"],
                token_grid_shape=state["grids"][index],
                text_mask=state["mask"],
                generator=rng,
            )
            loss = loss + value
            suffix = f"_{index}" if len(self.representation_fields) > 1 else ""
            metrics.update(
                {key + suffix: metric.detach() for key, metric in diagnostics.items()}
            )
        if state["feature_timestep"] is not None:
            metrics["feature_time"] = state["feature_timestep"].detach().float().mean()
        metrics["paired_feature_noise"] = loss.new_tensor(
            float(state["feature_timestep"] is not None)
        )
        metrics["rollout_steps"] = loss.new_tensor(state["steps"])
        metrics["rollout_nfe"] = loss.new_tensor(
            (int(accumulation > 1)) if generator_phase else state["steps"]
        )
        if accumulation > 1:
            # Backward owns the graph through loss; do not keep it in the cache.
            state.pop("real")
            state.pop("fake")
        if cursor == 2 * accumulation - 1:
            self._shared_batches.clear()
        return metrics, loss

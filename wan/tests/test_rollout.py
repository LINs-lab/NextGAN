from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from method.conditioning import TextCondition
from method.configs.builders.tbsm import make_config
from method.models.tbsm import TBSMVideoModel
from method.models.representation_base import WanRepresentationModel


class _SimulationHarness:
    _build_backward_time_trajectory = (
        TBSMVideoModel._build_backward_time_trajectory
    )
    backward_simulation = TBSMVideoModel.backward_simulation
    _generator = staticmethod(TBSMVideoModel._generator)
    _sigma = WanRepresentationModel._sigma

    def __init__(self) -> None:
        self.precision = torch.float32
        self.config = SimpleNamespace(
            rcm_sigma_max=80.0,
            rcm_mid_timesteps=(1.3, 1.0, 0.6),
            max_simulation_steps=4,
            guidance_scale=1.0,
        )
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.grad_states: list[bool] = []

    @staticmethod
    def sync(value, *, tensor_contract=None):
        return value

    def _predict_x0_cfg(self, value, _time, _condition, _uncondition):
        self.grad_states.append(torch.is_grad_enabled())
        return value + self.weight

    @staticmethod
    def _add_noise(clean, noise, _time):
        return clean + noise




class _DtypeNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        self.input_dtypes: list[torch.dtype] = []
        self.timestep_inputs: list[torch.Tensor] = []
        self.forward_kwargs: list[dict[str, object]] = []

    def forward(self, *, x_B_C_T_H_W, timesteps_B_T, crossattn_emb, **kwargs):
        del crossattn_emb
        self.input_dtypes.append(x_B_C_T_H_W.dtype)
        self.timestep_inputs.append(timesteps_B_T.detach().clone())
        self.forward_kwargs.append(dict(kwargs))
        return torch.zeros_like(x_B_C_T_H_W) + self.weight


class _PredictHarness:
    _predict_velocity = TBSMVideoModel._predict_velocity
    _predict_x0 = TBSMVideoModel._predict_x0
    _predict_x0_cfg = TBSMVideoModel._predict_x0_cfg

    def __init__(self) -> None:
        self.precision = torch.bfloat16
        self.net = _DtypeNet()
        self.config = SimpleNamespace(guidance_scale=2.0)

    @staticmethod
    def _sigma(timestep, like):
        del timestep
        return like.new_zeros(like.shape[0], 1, 1, 1, 1)


class _CFGFormulaHarness:
    _predict_x0 = TBSMVideoModel._predict_x0
    _predict_x0_cfg = TBSMVideoModel._predict_x0_cfg

    def __init__(self, guidance_scale: float) -> None:
        self.config = SimpleNamespace(guidance_scale=guidance_scale)
        self.velocity_conditions: list[TextCondition] = []

    def _predict_velocity(self, _noisy, _timestep, condition):
        self.velocity_conditions.append(condition)
        return condition.crossattn_emb

    @staticmethod
    def _sigma(_timestep, like):
        return like.new_ones(like.shape[0], 1)


class _SplitCFGFormulaHarness:
    _predict_velocity_cfg = TBSMVideoModel._predict_velocity_cfg
    _predict_x0_cfg = TBSMVideoModel._predict_x0_cfg

    def __init__(self) -> None:
        self.config = SimpleNamespace(
            guidance_scale=1.0,
        )
        self.calls: list[tuple[TextCondition, str]] = []

    def _predict_velocity(self, _noisy, _timestep, condition, _projected_context=None):
        self.calls.append((condition, "u"))
        return condition.crossattn_emb + 10.0

    @staticmethod
    def _sigma(_timestep, like):
        return like.new_ones(like.shape[0], 1)


class _ConditionHarness:
    _get_condition_uncondition = TBSMVideoModel._get_condition_uncondition

    def __init__(self) -> None:
        self.config = SimpleNamespace(
            guidance_scale=1.0,
        )
        self.unconditional_text_embedding = torch.full((1, 2, 3), -1.0)

    @staticmethod
    def conditioner(_data_batch):
        return TextCondition(crossattn_emb=torch.ones(2, 2, 3))


class _EmbeddingLoadHarness:
    _load_unconditional_embedding = TBSMVideoModel._load_unconditional_embedding

    def __init__(self) -> None:
        self.net = SimpleNamespace(text_len=4, text_dim=8)
        self.tensor_kwargs = {"device": "cpu", "dtype": torch.bfloat16}


class RCMBackwardSimulationTest(unittest.TestCase):
    def test_wan_timestep_maps_to_rf_interpolation_coefficient(self) -> None:
        model = WanRepresentationModel.__new__(WanRepresentationModel)
        like = torch.zeros(3, 1, 1, 1, 1, dtype=torch.float32)
        sigma = WanRepresentationModel._sigma(
            model, torch.tensor([1000.0, 333.3, 0.0]), like
        )
        torch.testing.assert_close(
            sigma.flatten(), torch.tensor([1.0, 0.3333, 0.0]), atol=1e-4, rtol=1e-4
        )

    def test_trajectory_is_max_first_and_decreasing(self) -> None:
        torch.manual_seed(3)
        model = _SimulationHarness()
        trajectory = model._build_backward_time_trajectory(
            1,
            4,
            device=torch.device("cpu"),
        )
        values = [float(time.item()) for time in trajectory]
        self.assertAlmostEqual(values[0], 1000.0 * 80.0 / 81.0, places=3)
        self.assertEqual(values[-1], 0.0)
        self.assertTrue(
            all(left > right for left, right in zip(values, values[1:]))
        )

    def test_only_last_denoise_has_grad(self) -> None:
        model = _SimulationHarness()
        condition = TextCondition(crossattn_emb=torch.zeros(1))
        output, times = model.backward_simulation(
            condition,
            None,
            (1,),
            2,
            with_grad=True,
            initial_noise=torch.zeros(1),
            rollout_seed=0,
            trajectory=[
                torch.tensor([[1000.0]]),
                torch.tensor([[500.0]]),
                torch.tensor([[0.0]]),
            ],
        )
        self.assertEqual(model.grad_states, [False, True])
        self.assertEqual(float(times[-2].item()), 500.0)
        output.sum().backward()
        self.assertEqual(model.weight.grad, torch.tensor(1.0))

    def test_artifact_capture_preserves_outputs_gradients_and_rng(self) -> None:
        condition = TextCondition(crossattn_emb=torch.zeros(2, 1))

        def run(n_steps, randomize_timesteps, return_artifacts):
            model = _SimulationHarness()
            # Use the real RF interpolation so sampled times affect the output.
            model._add_noise = WanRepresentationModel._add_noise.__get__(model)
            noise_generator = torch.Generator().manual_seed(123)
            initial_noise = torch.randn((2, 3), generator=noise_generator)
            # Randomized trajectories use the CPU global RNG, independently
            # of the explicit generator for initial and fresh rollout noise.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch.Generator().manual_seed(321).get_state())
                result = model.backward_simulation(
                    condition,
                    None,
                    initial_noise.shape,
                    n_steps,
                    with_grad=True,
                    initial_noise=initial_noise,
                    initial_noise_is_synchronized=True,
                    noise_generator=noise_generator,
                    return_artifacts=return_artifacts,
                    randomize_timesteps=randomize_timesteps,
                )
                output, times = (
                    (result.output, result.trajectory)
                    if return_artifacts else result
                )
                self.assertTrue(output.requires_grad)
                output.square().sum().backward()
                global_rng_state = torch.get_rng_state()
            self.assertEqual(model.grad_states, [False] * (n_steps - 1) + [True])
            self.assertIsNotNone(model.weight.grad)
            return (
                output.detach(), torch.stack(times), model.weight.grad,
                noise_generator.get_state(), global_rng_state,
            )

        for n_steps in (1, 4):
            for randomize_timesteps in (False, True):
                with self.subTest(
                    n_steps=n_steps, randomize_timesteps=randomize_timesteps,
                ):
                    captured = run(n_steps, randomize_timesteps, True)
                    compact = run(n_steps, randomize_timesteps, False)
                    for actual, expected in zip(compact, captured):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)



    def test_single_step_artifact_records_synchronized_initial_noise(self) -> None:
        model = _SimulationHarness()
        model.sync = lambda value: value + 7.0
        condition = TextCondition(crossattn_emb=torch.zeros(1))

        artifacts = model.backward_simulation(
            condition,
            None,
            (1,),
            1,
            initial_noise=torch.zeros(1),
            rollout_seed=0,
            return_artifacts=True,
        )

        torch.testing.assert_close(artifacts.final_noise, torch.full((1,), 7.0))
        torch.testing.assert_close(
            artifacts.pre_final_latent, torch.full((1,), 7.0 * 80.0 / 81.0)
        )

    def test_initial_noise_and_fresh_noise_are_distinct_when_replaying_seed(self) -> None:
        model = _SimulationHarness()
        condition = TextCondition(crossattn_emb=torch.zeros(1))
        seed = 123
        noise_generator = torch.Generator().manual_seed(seed)
        initial_noise = torch.randn((1,), generator=noise_generator)
        expected_generator = torch.Generator().manual_seed(seed)
        torch.randn((1,), generator=expected_generator)
        expected_fresh_noise = torch.randn((1,), generator=expected_generator)
        fresh_noises: list[torch.Tensor] = []

        def add_noise(clean, noise, _time):
            fresh_noises.append(noise.detach().clone())
            return clean + noise

        model._add_noise = add_noise
        model.backward_simulation(
            condition,
            None,
            (1,),
            2,
            with_grad=False,
            initial_noise=initial_noise,
            initial_noise_is_synchronized=True,
            noise_generator=noise_generator,
            rollout_seed=seed,
            trajectory=[
                torch.tensor([[1000.0]]),
                torch.tensor([[500.0]]),
                torch.tensor([[0.0]]),
            ],
        )

        self.assertEqual(len(fresh_noises), 1)
        self.assertFalse(torch.equal(initial_noise, fresh_noises[0]))
        torch.testing.assert_close(fresh_noises[0], expected_fresh_noise)

    def test_wan_forward_inputs_stay_in_model_dtype(self) -> None:
        model = _PredictHarness()
        condition = TextCondition(crossattn_emb=torch.zeros(1, 2, dtype=torch.bfloat16))
        noisy = torch.zeros(1, 1, 1, 1, 1, dtype=torch.float32)
        model._predict_x0(noisy, torch.tensor([500.0]), condition)
        self.assertEqual(model.net.input_dtypes, [torch.bfloat16])
        self.assertEqual(
            model.net.forward_kwargs[0].get("skip_cp_input_broadcast"), True
        )

    def test_wan_forward_uses_uniform_video_timestep(self) -> None:
        model = _PredictHarness()
        condition = TextCondition(
            crossattn_emb=torch.zeros(2, 2, dtype=torch.bfloat16)
        )
        noisy = torch.zeros(2, 1, 3, 1, 1, dtype=torch.float32)

        model._predict_x0(noisy, torch.tensor([500.0, 250.0]), condition)

        self.assertEqual(model.net.timestep_inputs[0].shape, (2, 1))
        torch.testing.assert_close(
            model.net.timestep_inputs[0],
            torch.tensor([[500.0], [250.0]], dtype=torch.bfloat16),
        )

    def test_cfg_combines_conditional_and_unconditional_predictions(self) -> None:
        model = _CFGFormulaHarness(guidance_scale=5.0)
        condition = TextCondition(
            crossattn_emb=torch.full((1, 1), 2.0, dtype=torch.bfloat16)
        )
        uncondition = TextCondition(
            crossattn_emb=torch.full((1, 1), 1.0, dtype=torch.bfloat16)
        )

        result = model._predict_x0_cfg(
            torch.zeros(1, 1),
            torch.zeros(1),
            condition,
            uncondition,
        )

        torch.testing.assert_close(result, torch.full((1, 1), -6.0))
        self.assertEqual(result.dtype, torch.float32)

    def test_guidance_one_uses_only_one_conditional_forward(self) -> None:
        model = _CFGFormulaHarness(guidance_scale=1.0)
        condition = TextCondition(
            crossattn_emb=torch.full((1, 1), 2.0, dtype=torch.bfloat16)
        )
        uncondition = TextCondition(
            crossattn_emb=torch.full((1, 1), 1.0, dtype=torch.bfloat16)
        )

        result = model._predict_x0_cfg(
            torch.zeros(1, 1),
            torch.zeros(1),
            condition,
            uncondition,
        )

        torch.testing.assert_close(result, torch.full((1, 1), -2.0))
        self.assertEqual(model.velocity_conditions, [condition])


    def test_conditional_single_head_forward(self) -> None:
        model = _SplitCFGFormulaHarness()
        condition = TextCondition(crossattn_emb=torch.full((1, 1), 2.0))
        uncondition = TextCondition(crossattn_emb=torch.full((1, 1), 1.0))

        output = model._predict_x0_cfg(
            torch.zeros(1, 1),
            torch.zeros(1),
            condition,
            uncondition,
        )

        torch.testing.assert_close(output, torch.full((1, 1), -12.0))
        self.assertEqual(model.calls, [(condition, "u")])

    def test_cfg_builds_a_distinct_unconditional_condition(self) -> None:
        model = _ConditionHarness()
        model.config.guidance_scale = 2.0

        condition, uncondition = model._get_condition_uncondition({})

        self.assertIsNot(condition, uncondition)
        torch.testing.assert_close(
            uncondition.crossattn_emb,
            model.unconditional_text_embedding.expand(2, -1, -1),
        )

    def test_unconditional_embedding_loader_validates_artifact(self) -> None:
        model = _EmbeddingLoadHarness()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "negative.pt"
            expected = torch.randn(1, 4, 8, dtype=torch.bfloat16)
            torch.save(expected, path)

            loaded = model._load_unconditional_embedding(str(path))

            torch.testing.assert_close(loaded, expected)

            torch.save(torch.zeros_like(expected), path)
            with self.assertRaisesRegex(ValueError, "must not be all zero"):
                model._load_unconditional_embedding(str(path))

            torch.save(torch.ones(1, 3, 8), path)
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                model._load_unconditional_embedding(str(path))

    def test_tbsm_recipe_uses_single_conditional_forward(self) -> None:
        config = make_config()
        self.assertEqual(config.model.config.guidance_scale, 1.0)
        self.assertEqual(config.model.config.unconditional_embedding_path, "")


if __name__ == "__main__":
    unittest.main()

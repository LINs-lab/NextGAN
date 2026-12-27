"""The retained rCM sampling callback saves only on its parallel output rank."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from method.sampling import rcm_callbacks as sampling
from third_party.imaginaire.utils import parallel_state_helper


@pytest.mark.parametrize("cp_rank", [0, 1])
def test_rcm_sample_callback_reaches_output_rank_selection(monkeypatch, cp_rank):
    monkeypatch.setattr(parallel_state_helper, "parallel_state", SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
        get_context_parallel_rank=lambda: cp_rank,
    ))
    monkeypatch.setattr(sampling.dist, "all_reduce", lambda *args, **kwargs: None)
    callback = sampling.EveryNDrawSample_Distill.__new__(sampling.EveryNDrawSample_Distill)
    callback.is_ema = False
    callback.data_parallel_id = 0
    callback.num_sampling_step = 50
    callback.run_save = Mock(return_value="sample.mp4")
    latent = torch.ones(1, 2, 1, 2, 2)
    steps = []

    def generate(data, **kwargs):
        steps.append(kwargs["num_steps"])
        return latent * kwargs["num_steps"]

    model = SimpleNamespace(
        get_data_and_condition=lambda data: (latent, latent, None, None),
        generate_samples_from_batch=generate,
        generate_samples_from_batch_teacher=lambda *args, **kwargs: latent * 3,
    )
    result = callback.sample(None, model, {}, None, None, 7)
    assert steps == [1, 2]
    if cp_rank == 0:
        assert result == ("sample.mp4", 4.0)
        assert callback.run_save.call_count == 1
        assert len(callback.run_save.call_args.args[0]) == 4
    else:
        assert result == (None, None)
        callback.run_save.assert_not_called()

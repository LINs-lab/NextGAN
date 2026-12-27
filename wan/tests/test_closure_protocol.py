"""Exercise the common closure interface without loading video model weights."""
from types import SimpleNamespace

import pytest
import torch

from method.models.rcm_causal import T2VCausalModel
from method.models.rcm import T2VDistillModel_rCM
from method.models.tbsm import TBSMVideoModel
from method.training.trainer import TrainingClosure


@pytest.mark.parametrize("cursor", [0, 1])
def test_native_tbsm_closure_accepts_accumulation_cursor(cursor):
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    model = SimpleNamespace(_compute_step=lambda data, iteration: (
        {"iteration": iteration}, parameter.square(), parameter * 3,
    ))
    specs = tuple(TBSMVideoModel.training_step_closures(model, {}, 7, grad_accum_iter=cursor))
    assert len(specs) == 1 and isinstance(specs[0], TrainingClosure)
    output, loss = specs[0].closure()
    loss.backward()
    assert output == {"iteration": 7}
    torch.testing.assert_close(loss, torch.tensor(10.0))
    torch.testing.assert_close(parameter.grad, torch.tensor(7.0))


@pytest.mark.parametrize("cursor", [0, 1])
def test_rcm_critic_closure_accepts_accumulation_cursor(cursor):
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    context = object()
    model = SimpleNamespace(
        get_data_and_condition=lambda data: (None, None, None, None),
        _make_training_ctx=lambda *args: context,
        is_student_phase=lambda iteration: False,
        training_step_critic=lambda ctx, iteration: ({"context": ctx}, parameter.square()),
    )
    specs = tuple(T2VDistillModel_rCM.training_step_closures(model, {}, 7, grad_accum_iter=cursor))
    output, loss = specs[0].closure()
    loss.backward()
    assert output["context"] is context
    torch.testing.assert_close(parameter.grad, torch.tensor(4.0))


@pytest.mark.parametrize("cursor", [0, 1])
def test_causal_closure_accepts_accumulation_cursor(cursor):
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    model = SimpleNamespace(
        config=SimpleNamespace(training_type="tf"),
        _tf_step=lambda data, iteration: (data, parameter.square()),
    )
    specs = tuple(T2VCausalModel.training_step_closures(model, {"id": 7}, 1, grad_accum_iter=cursor))
    output, loss = specs[0].closure()
    loss.backward()
    assert output == {"id": 7}
    torch.testing.assert_close(parameter.grad, torch.tensor(4.0))

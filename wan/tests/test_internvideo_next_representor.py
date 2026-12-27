"""Real CPU patch stems exercise InternVideo's input precision boundary."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from method.representations.internvideo_next.representor import (
    InternVideoNextRepresentor,
)

DTYPES = (torch.float32, torch.bfloat16, torch.float16)
PROCESSOR = SimpleNamespace(image_mean=(.5, .5, .5), image_std=(.5, .5, .5))


def _config(feat_dim):
    return SimpleNamespace(model_config={
        "num_frames": 16, "img_size": 8, "patch_size": 4,
        "tubelet_size": 2, "embed_dim": feat_dim,
    })


class _PatchStem(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        # Neither integer parameters nor FP32 statistics choose the stem's dtype.
        self.marker = nn.Parameter(torch.zeros(1, dtype=torch.int64), requires_grad=False)
        self.projection = nn.Conv3d(3, 4, (2, 4, 4), stride=(2, 4, 4)).to(dtype=dtype)
        self.register_buffer("statistics", torch.ones(1, dtype=torch.float32))
        self.config = _config(4)
        self.calls = []

    def extract_features(self, *, pixel_values):
        self.calls.append((pixel_values.dtype, pixel_values.device, torch.is_grad_enabled()))
        return self.projection(pixel_values).flatten(2).transpose(1, 2)


class _BufferedPatchStem(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.marker = nn.Parameter(torch.zeros(1, dtype=torch.int64), requires_grad=False)
        self.register_buffer("weight", torch.randn(4, 3, 2, 4, 4, dtype=dtype))
        self.config = _config(4)
        self.calls = []

    def extract_features(self, *, pixel_values):
        self.calls.append(pixel_values.dtype)
        return F.conv3d(pixel_values, self.weight, stride=(2, 4, 4)).flatten(2).transpose(1, 2)


class _ParameterlessStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.zeros(1, dtype=torch.int64))
        self.config = _config(3)
        self.calls = []

    def extract_features(self, *, pixel_values):
        self.calls.append(pixel_values.dtype)
        return F.avg_pool3d(pixel_values, (2, 4, 4), stride=(2, 4, 4)).flatten(2).transpose(1, 2)


@pytest.fixture(autouse=True)
def _single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("model_dtype", DTYPES)
@pytest.mark.parametrize("input_dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("requires_grad", (False, True))
def test_f81_stem_dtype_grid_freezing_and_input_gradient(model_dtype, input_dtype, requires_grad):
    torch.manual_seed(158)
    backbone = _PatchStem(model_dtype)
    representor = InternVideoNextRepresentor(model=backbone, processor=PROCESSOR)
    representor.train(True)
    before = {name: value.detach().clone() for name, value in backbone.named_parameters()}
    video = torch.rand(1, 3, 81, 10, 14, dtype=input_dtype, requires_grad=True)
    tokens = representor.extract_tokens(video, requires_grad=requires_grad)
    assert representor.token_grid_shape(video) == (41, 2, 2)
    assert tokens.shape == (1, 164, 4)
    assert tokens.dtype == model_dtype
    assert tokens.device == video.device == torch.device("cpu")
    assert all(dtype == model_dtype and device == video.device for dtype, device, _ in backbone.calls)
    assert not representor.training and not backbone.training
    if requires_grad:
        tokens.float().square().mean().backward()
        assert video.grad is not None and torch.isfinite(video.grad).all()
        assert video.grad.abs().max() > 0
    else:
        assert not tokens.requires_grad and video.grad is None
    for name, parameter in backbone.named_parameters():
        assert not parameter.requires_grad and parameter.grad is None
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("model_dtype", DTYPES)
def test_floating_buffer_fallback_preserves_input_gradient(model_dtype):
    backbone = _BufferedPatchStem(model_dtype)
    representor = InternVideoNextRepresentor(model=backbone, processor=PROCESSOR)
    video = torch.rand(1, 3, 17, 8, 8, requires_grad=True)
    tokens = representor.extract_tokens(video, requires_grad=True)
    assert tokens.shape == (1, 36, 4)
    assert all(dtype == model_dtype for dtype in backbone.calls)
    tokens.float().square().mean().backward()
    assert video.grad is not None and torch.isfinite(video.grad).all()
    assert video.grad.abs().max() > 0


def test_no_floating_state_keeps_preprocessing_dtype_and_input_gradient():
    backbone = _ParameterlessStem()
    representor = InternVideoNextRepresentor(model=backbone, processor=PROCESSOR)
    video = torch.rand(1, 3, 17, 8, 8, dtype=torch.bfloat16, requires_grad=True)
    tokens = representor.extract_tokens(video, requires_grad=True)
    assert tokens.shape == (1, 36, 3)
    assert tokens.dtype == torch.float32
    assert all(dtype == torch.float32 for dtype in backbone.calls)
    tokens.sum().backward()
    assert video.grad is not None and torch.isfinite(video.grad).all()


def test_runtime_model_dtype_change_is_observed_without_rebuilding_adapter():
    backbone = _PatchStem(torch.float32)
    representor = InternVideoNextRepresentor(model=backbone, processor=PROCESSOR)
    video = torch.rand(1, 3, 16, 8, 8)
    assert representor.extract_tokens(video, requires_grad=False).dtype == torch.float32
    backbone.to(dtype=torch.bfloat16)
    assert representor.extract_tokens(video, requires_grad=False).dtype == torch.bfloat16


def test_outer_no_grad_remains_authoritative():
    backbone = _PatchStem(torch.bfloat16)
    representor = InternVideoNextRepresentor(model=backbone, processor=PROCESSOR)
    video = torch.rand(1, 3, 16, 8, 8, requires_grad=True)
    with torch.no_grad():
        tokens = representor.extract_tokens(video, requires_grad=True)
    assert not tokens.requires_grad and video.grad is None
    assert all(not grad_enabled for _, _, grad_enabled in backbone.calls)

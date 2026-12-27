import importlib
from unittest import mock


def test_umt5_import_does_not_query_cuda_device():
    module = importlib.import_module("method.backbones.umt5")
    with mock.patch("torch.cuda.current_device", side_effect=AssertionError):
        module = importlib.reload(module)

    assert module.UMT5EncoderModel.__init__.__defaults__[2] is None


def test_jvp_helper_import_does_not_require_flash_attn():
    module = importlib.import_module("method.objectives.rcm.jvp_helper")
    assert module.TensorWithT is not None

from __future__ import annotations

import collections
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from method.conditioning import TextCondition
from method.models.tbsm import TBSMVideoModel


class _TensorMetadata:
    def __init__(self, shape) -> None:
        self.size = torch.Size(shape)


class _StorageReader:
    def __init__(self, metadata) -> None:
        self._metadata = SimpleNamespace(state_dict_metadata=metadata)

    def read_metadata(self):
        return self._metadata


class _Conditioner:
    @staticmethod
    def __call__(data_batch):
        return TextCondition(
            crossattn_emb=data_batch["t5_text_embeddings"]
        )


class BaseCheckpointValidationTest(unittest.TestCase):
    def _model(self) -> TBSMVideoModel:
        model = TBSMVideoModel.__new__(TBSMVideoModel)
        nn.Module.__init__(model)
        model.net = nn.Linear(2, 2)
        return model

    def test_missing_base_tensor_fails_before_loading(self) -> None:
        model = self._model()
        state = collections.OrderedDict(model.net.state_dict())
        metadata = {
            "net.weight": _TensorMetadata(state["weight"].shape),
        }

        with (
            mock.patch(
                "method.models.representation_base.FileSystemReader",
                return_value=_StorageReader(metadata),
            ),
            mock.patch(
                "method.models.representation_base.get_model_state_dict",
                return_value=state,
            ),
            mock.patch("method.models.representation_base.torch.distributed.checkpoint.load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "missing=.*net.bias"):
                model._load_base_dcp("unused")

        load.assert_not_called()

    def test_shape_mismatch_fails_before_loading(self) -> None:
        model = self._model()
        state = collections.OrderedDict(model.net.state_dict())
        metadata = {
            "net.weight": _TensorMetadata((3, 2)),
            "net.bias": _TensorMetadata(state["bias"].shape),
        }

        with (
            mock.patch(
                "method.models.representation_base.FileSystemReader",
                return_value=_StorageReader(metadata),
            ),
            mock.patch(
                "method.models.representation_base.get_model_state_dict",
                return_value=state,
            ),
            mock.patch("method.models.representation_base.torch.distributed.checkpoint.load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "shape_mismatches"):
                model._load_base_dcp("unused")

        load.assert_not_called()


class ValidationStepTest(unittest.TestCase):
    def test_validation_reports_representation_metrics(self) -> None:
        model = TBSMVideoModel.__new__(TBSMVideoModel)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(
            input_latents_normalized=True,
            guidance_scale=1.0,
        )
        model.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
        model.conditioner = _Conditioner()
        matcher = nn.Module()
        matcher.representor = nn.Identity()
        model.matchers = nn.ModuleList([matcher])

        clean = torch.ones(1, 1, 1, 1, 1)
        fake = torch.zeros_like(clean)
        real_tokens = torch.ones(1, 2, 3)
        fake_tokens = torch.zeros_like(real_tokens)
        data_batch = {
            "latents": clean,
            "t5_text_embeddings": torch.ones(1, 2, 4),
        }

        with (
            mock.patch.object(
                model,
                "backward_simulation",
                return_value=(fake, None),
            ) as simulation,
            mock.patch.object(
                model,
                "_represent",
                side_effect=[(real_tokens,), (fake_tokens,)],
            ),
        ):
            metrics, loss = model.validation_step(data_batch, iteration=5)

        self.assertEqual(simulation.call_args.kwargs["n_steps"], 1)
        self.assertIn("validation_representation_mse", metrics)
        self.assertIn("validation_similarity", metrics)
        self.assertGreater(float(loss), 0.0)


if __name__ == "__main__":
    unittest.main()

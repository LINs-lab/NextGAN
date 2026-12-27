"""AdamW checkpoints sanitized by the production GAN save path must resume exactly."""
import copy
import tempfile
import unittest

import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from method.checkpointing.dcp import DefaultLoadPlanner, OptimizerWrapper, strip_unpicklable


class AdamWNullableCheckpointTest(unittest.TestCase):
    def pair(self, **kwargs):
        model = nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-6, **kwargs)
        return model, optimizer

    def step(self, model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones(2, 3)).square().mean().backward()
        optimizer.step()

    def assert_state_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
            else:
                self.assertEqual(actual[key], value, key)

    def test_sanitized_checkpoint_restores_moments_steps_and_next_update(self):
        model, optimizer = self.pair()
        self.step(model, optimizer)
        self.step(model, optimizer)
        expected = copy.deepcopy(OptimizerWrapper(model, optimizer).state_dict())
        sanitized = strip_unpicklable(expected)
        self.assertTrue(any(k.endswith('.foreach') for k in expected.keys() - sanitized.keys()))
        restored, resumed = self.pair()
        restored.load_state_dict(model.state_dict())
        with tempfile.TemporaryDirectory() as path:
            dcp.save(sanitized, checkpoint_id=path)
            OptimizerWrapper(restored, resumed).load_from_reader(
                dcp.FileSystemReader(path), DefaultLoadPlanner(allow_partial_load=False)
            )
        self.assert_state_equal(OptimizerWrapper(restored, resumed).state_dict(), expected)
        self.step(model, optimizer)
        self.step(restored, resumed)
        self.assert_state_equal(restored.state_dict(), model.state_dict())
        self.assert_state_equal(
            OptimizerWrapper(restored, resumed).state_dict(),
            OptimizerWrapper(model, optimizer).state_dict(),
        )

    def test_saved_foreach_value_is_loaded_instead_of_defaulted(self):
        model, optimizer = self.pair(foreach=True)
        self.step(model, optimizer)
        restored, resumed = self.pair()
        with tempfile.TemporaryDirectory() as path:
            dcp.save(strip_unpicklable(OptimizerWrapper(model, optimizer).state_dict()), checkpoint_id=path)
            OptimizerWrapper(restored, resumed).load_from_reader(
                dcp.FileSystemReader(path), DefaultLoadPlanner(allow_partial_load=False)
            )
        self.assertIs(resumed.param_groups[0]['foreach'], True)

    def test_required_metadata_stays_strict(self):
        for missing, target_options in [('lr', {}), ('foreach', {'foreach': True})]:
            with self.subTest(missing=missing):
                model, optimizer = self.pair()
                self.step(model, optimizer)
                state = strip_unpicklable(OptimizerWrapper(model, optimizer).state_dict())
                state = {key: value for key, value in state.items() if not key.endswith('.' + missing)}
                restored, resumed = self.pair(**target_options)
                with tempfile.TemporaryDirectory() as path:
                    dcp.save(state, checkpoint_id=path)
                    with self.assertRaises(dcp.CheckpointException) as error:
                        OptimizerWrapper(restored, resumed).load_from_reader(
                            dcp.FileSystemReader(path), DefaultLoadPlanner(allow_partial_load=False)
                        )
                self.assertIn('Missing key in checkpoint state_dict', str(error.exception))


if __name__ == '__main__':
    unittest.main()

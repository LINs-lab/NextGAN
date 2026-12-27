import unittest

import torch

from method.backbones.vae import WanVAE_


def _make_model() -> WanVAE_:
    torch.manual_seed(7)
    model = WanVAE_(
        dim=8,
        z_dim=4,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
    )
    return model.eval().requires_grad_(False)


class TestWanVAEStreamingState(unittest.TestCase):
    def test_explicit_stream_state_matches_full_decode(self):
        reference = _make_model()
        streaming = _make_model()
        streaming.load_state_dict(reference.state_dict())
        scale = [0.0, 1.0]
        latent = torch.randn(1, 4, 5, 2, 2)

        expected = reference.decode(latent, scale)
        state = ()
        outputs = []
        for frame in latent.split(1, dim=2):
            output, state = streaming.decode_with_state(frame, scale, state)
            outputs.append(output)
        torch.testing.assert_close(torch.cat(outputs, dim=2), expected)
        self.assertTrue(state)
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in state))


if __name__ == "__main__":
    unittest.main()

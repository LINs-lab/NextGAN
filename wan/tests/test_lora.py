from __future__ import annotations

import unittest

import torch
from omegaconf import OmegaConf
from torch import nn

from method.backbones.lora import (
    LoRAConfig,
    LoRALinear,
    initialize_lora_weights,
    inject_lora,
    merge_lora,
)


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(4, 4)
        self.k = nn.Linear(4, 4)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.q(value) + self.k(value)

    def init_weights(self) -> None:
        nn.init.normal_(self.q.weight)
        if self.q.bias is not None:
            self.q.bias.data.zero_()


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.self_attn(value)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block()])

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.blocks[0](value)




class LoRATest(unittest.TestCase):
    def test_structured_config_does_not_require_dataclass_property(self) -> None:
        config = OmegaConf.structured(LoRAConfig(rank=4, alpha=8))
        layer = LoRALinear(nn.Linear(3, 2), config)

        self.assertEqual(layer.scale, 2.0)

    def test_meta_materialization_supports_linear_style_initialization(self) -> None:
        with torch.device("meta"):
            model = _Model()
            inject_lora(
                model,
                LoRAConfig(
                    enabled=True,
                    rank=2,
                    targets=("blocks.*.self_attn.q",),
                ),
            )
        model.to_empty(device="cpu")
        layer = model.blocks[0].self_attn.q
        self.assertIsInstance(layer, LoRALinear)
        model.blocks[0].self_attn.init_weights()
        initialize_lora_weights(model)
        self.assertIs(layer.weight, layer.base.weight)
        self.assertIs(layer.bias, layer.base.bias)
        self.assertEqual(layer.in_features, layer.base.in_features)
        self.assertEqual(layer.out_features, layer.base.out_features)
        torch.testing.assert_close(layer.lora_B, torch.zeros_like(layer.lora_B))

    def test_zero_initialized_adapter_preserves_output(self) -> None:
        model = _Model()
        value = torch.randn(2, 4)
        expected = model(value)
        names = inject_lora(
            model,
            LoRAConfig(enabled=True, rank=2, targets=("blocks.*.self_attn.q",)),
        )
        self.assertEqual(names, ("blocks.0.self_attn.q",))
        torch.testing.assert_close(model(value), expected)

    def test_only_adapter_is_trainable(self) -> None:
        model = _Model()
        inject_lora(
            model,
            LoRAConfig(enabled=True, rank=2, targets=("blocks.*.self_attn.q",)),
        )
        trainable = [name for name, value in model.named_parameters() if value.requires_grad]
        self.assertEqual(
            trainable,
            ["blocks.0.self_attn.q.lora_A", "blocks.0.self_attn.q.lora_B"],
        )



    def test_merge_preserves_trained_adapter_output(self) -> None:
        model = _Model()
        inject_lora(
            model,
            LoRAConfig(enabled=True, rank=2, alpha=4, targets=("blocks.*.self_attn.q",)),
        )
        layer = model.blocks[0].self_attn.q
        self.assertIsInstance(layer, LoRALinear)
        nn.init.normal_(layer.lora_B)
        value = torch.randn(2, 4)
        expected = model(value)
        merge_lora(model)
        self.assertIsInstance(model.blocks[0].self_attn.q, nn.Linear)
        torch.testing.assert_close(model(value), expected)


if __name__ == "__main__":
    unittest.main()

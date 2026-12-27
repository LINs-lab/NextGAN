from __future__ import annotations

import unittest

import torch

from method.conditioning import TextAttr, TextConditioner


def _conditioner(**embedders: TextAttr) -> TextConditioner:
    conditioner = TextConditioner.__new__(TextConditioner)
    torch.nn.Module.__init__(conditioner)
    conditioner.embedders = torch.nn.ModuleDict(embedders)
    return conditioner


class ConditionerFastPathTest(unittest.TestCase):
    def test_zero_dropout_returns_original_tensor(self) -> None:
        embedder = TextAttr(input_key=["embedding"], dropout_rate=0.0)
        embedding = torch.randn(2, 3, 4)

        output = embedder.random_dropout_input(embedding)

        self.assertIs(output, embedding)

    def test_zero_dropout_does_not_load_empty_string_embedding(self) -> None:
        embedder = TextAttr(
            input_key=["embedding"],
            dropout_rate=0.0,
            use_empty_string=True,
            empty_string_embeddings_path="/path/that/must/not/be/read.pt",
        )
        embedding = torch.randn(2, 3, 4)

        output = embedder.random_dropout_input(embedding)

        self.assertIs(output, embedding)

    def test_nonzero_dropout_keeps_existing_behavior(self) -> None:
        embedder = TextAttr(input_key=["embedding"], dropout_rate=1.0)
        embedding = torch.randn(2, 3, 4)

        output = embedder.random_dropout_input(embedding)

        self.assertIsNot(output, embedding)
        torch.testing.assert_close(output, torch.zeros_like(embedding))

    def test_single_output_skips_concatenation_copy(self) -> None:
        conditioner = _conditioner(
            text=TextAttr(input_key=["embedding"], dropout_rate=0.0)
        )
        embedding = torch.randn(2, 3, 4)

        output = conditioner._forward({"embedding": embedding})

        self.assertIs(output["crossattn_emb"], embedding)

    def test_multiple_outputs_are_still_concatenated(self) -> None:
        conditioner = _conditioner(
            first=TextAttr(input_key=["first"], dropout_rate=0.0),
            second=TextAttr(input_key=["second"], dropout_rate=0.0),
        )
        first = torch.randn(2, 3, 4)
        second = torch.randn(2, 5, 4)

        output = conditioner._forward({"first": first, "second": second})

        torch.testing.assert_close(
            output["crossattn_emb"], torch.cat((first, second), dim=1)
        )


if __name__ == "__main__":
    unittest.main()

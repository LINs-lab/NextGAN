from __future__ import annotations

import unittest
from unittest import mock

import torch

from method.runtime.distributed.ring_attention import RingAttentionOp
from method.runtime.kv_cache import AttnContext
from method.runtime.rope import RopeCache, apply_rope


class RingAttentionLocalTest(unittest.TestCase):
    def test_local_fallback_applies_rope_to_query_and_key(self) -> None:
        query = torch.arange(32, dtype=torch.float32).reshape(1, 4, 2, 4)
        key = query.flip(1).clone()
        value = torch.ones_like(query)
        query_freqs = torch.linspace(0.1, 1.6, 8).reshape(4, 2)
        key_freqs = torch.linspace(0.2, 1.7, 8).reshape(4, 2)
        context = AttnContext(
            rope=RopeCache(
                query_freqs=query_freqs,
                key_freqs=key_freqs,
                use_fused=False,
            )
        )

        def fake_attention(q, k, v):
            return q + 2 * k + 3 * v

        expected = fake_attention(
            apply_rope(query, query_freqs, fused=False),
            apply_rope(key, key_freqs, fused=False),
            value,
        )
        with mock.patch("method.runtime.attention.attention", side_effect=fake_attention):
            actual = RingAttentionOp()(query, key, value, attn_ctx=context)

        torch.testing.assert_close(actual, expected)

    def test_local_fallback_without_rope_preserves_inputs(self) -> None:
        query = torch.randn(1, 4, 2, 4)
        key = torch.randn_like(query)
        value = torch.randn_like(query)

        with mock.patch(
            "method.runtime.attention.attention", return_value=query
        ) as attention:
            actual = RingAttentionOp()(query, key, value)

        self.assertIs(actual, query)
        passed_query, passed_key, passed_value = attention.call_args.args
        self.assertIs(passed_query, query)
        self.assertIs(passed_key, key)
        self.assertIs(passed_value, value)


if __name__ == "__main__":
    unittest.main()

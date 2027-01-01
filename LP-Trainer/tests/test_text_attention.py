"""Grouped attention keeps KV grouping and the full causal token sequence."""

import unittest

import torch
from torch.nn import functional as F

from lp_trainer.models.text_attention import GroupedAttention, attention_context


class TextAttentionTests(unittest.TestCase):
    def test_grouped_query_attention_matches_native(self):
        generator = torch.Generator().manual_seed(42)
        for size in (29, 64, 127):
            query = torch.randn(1, 8, size, 16, generator=generator)
            key = torch.randn(1, 2, size, 16, generator=generator)
            value = torch.randn(1, 2, size, 16, generator=generator)
            with torch.inference_mode():
                opts = {"enable_gqa": True, "is_causal": True, "scale": 0.37}
                reference = F.scaled_dot_product_attention(query, key, value, **opts)
                with GroupedAttention() as grouped:
                    actual = F.scaled_dot_product_attention(query, key, value, **opts)
                self.assertEqual(grouped.calls, 1)
                torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)

    def test_scope_does_not_change_training_custom_masks_or_short_prompts(self):
        q = torch.randn(1, 4, 9, 8)
        kv = torch.randn(1, 2, 9, 8)
        sdpa = F.scaled_dot_product_attention
        with GroupedAttention() as mode:
            sdpa(q, kv, kv, is_causal=True, enable_gqa=True)
            with torch.inference_mode():
                sdpa(q, kv, kv, attn_mask=torch.ones(9, 9, dtype=torch.bool), enable_gqa=True)
                sdpa(q, kv, kv, enable_gqa=True)
                sdpa(q, q, q, is_causal=True)
        self.assertEqual(mode.calls, 0)
        self.assertIs(F.scaled_dot_product_attention, sdpa)
        with attention_context(torch.device("cuda"), 1024) as context:
            self.assertIsNone(context)

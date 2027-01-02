from types import SimpleNamespace
import unittest

from lp_trainer.components.moss_image.projection_budget import ProjectionBudget, placement_value


class BudgetTests(unittest.TestCase):
    def make(self, mode="cost", *, limit=6 << 30):
        return ProjectionBudget(dict(microbatch_token_rows=8514, attention_rows=8576,
                                     microbatch_items=2, segmented_attention=True),
                                dict(dim=3072, ffn_dim=8192, num_heads=24),
                                32, 32, 1, limit, policy=mode)

    def test_independent_layout_and_byte_ceilings(self):
        cost, attention = self.make(), self.make("qkv")
        self.assertGreater(attention.full.qkv, cost.full.qkv)
        self.assertGreaterEqual(cost.full.avoided, attention.full.avoided)
        for plan in [cost, attention, self.make("resident")]:
            for level in (2, 1, 0):
                plan.level = level
                limit = (0, plan.reduced.size, plan.full.size)[level]
                for rows, padded, batch in [(8514, 8576, 2), (8372, 8448, 2), (4205, 4224, 1)]:
                    layout = plan.select(rows, padded, batch=batch)
                    self.assertLessEqual(layout.size, limit)
                    self.assertLessEqual(max(layout.qkv, layout.output, layout.gates), 32)
            self.assertEqual(plan.summary()["used"], 6)
            self.assertEqual(plan.select(8560, 8576).size, 0)
        self.assertEqual(self.make(limit=100).full.size, 0)

    def test_split_can_keep_qkv_without_gates_and_prefer_less_streaming(self):
        plan = self.make("qkv", limit=5 << 30)
        roomy = self.make("qkv")
        self.assertEqual(roomy.boundary(0, roomy.full, SimpleNamespace(), None), (True, True))
        self.assertEqual(plan.full.gates, 0)
        self.assertEqual(plan.boundary(0, plan.full, SimpleNamespace(), None), (True, False))
        self.assertGreater(placement_value(plan.full, 0, 32, 15, 10, "resident"),
                           placement_value(plan.full, 0, 32, 27, 10, "resident"))

from types import SimpleNamespace as NS
import unittest

import torch

from lp_trainer.files import UserError
from lp_trainer.kernels.moss_counts import projection_counts
from lp_trainer.kernels.stats import dispatch_metrics
from lp_trainer.methods.weights import _verify


class AuditTests(unittest.TestCase):
    def test_projection_counts_accept_prefix_and_skip_partial_layouts(self):
        p = NS(gemm_plan=object())
        model = NS(layers=[NS(proj=dict.fromkeys(range(6), p))] * 42, uncheckpointed_prefix=10, cached_gates=16)
        ops = dict(int8_gemm=dict(forward_calls=528, backward_calls=378),
                   moss_residual_fusion=dict(projected=40), moss_frozen_ffn=dict(projected=20),
                   moss_cache_policy=dict(microbatches=2, expected_replays=84))
        targets = list(range(32 * 6))
        report = projection_counts(model, ops, 2, targets)
        self.assertTrue(report["matched"])
        self.assertEqual(report["replays"], 84)
        ops["int8_gemm"]["forward_calls"] += 1
        mismatch = projection_counts(model, ops, 2, targets)
        self.assertFalse(mismatch["matched"])
        self.assertEqual(dispatch_metrics(dict(moss_projection_counts=mismatch))["moss_projection_mismatch"], 1)
        # Sampling or validation can add forwards without additional backwards.
        model.joint_forwards = 3
        observed = projection_counts(model, ops, 2, targets)
        self.assertEqual(observed["forward"], 589)
        self.assertNotIn("matched", observed)
        self.assertNotIn("moss_projection_mismatch", dispatch_metrics(dict(moss_projection_counts=observed)))
        model.joint_forwards = 2
        ops["moss_cache_policy"]["disabled"] = 1
        self.assertNotIn("matched", projection_counts(model, ops, 2, targets))

    def test_wrong_type_wrong_metadata_and_empty_factor(self):
        state = {"test.lora_up.weight": torch.zeros(5, 3), "test.alpha": torch.tensor(2.)}
        saved = NS(keys=state.keys, metadata=lambda: {}, get_tensor=state.get)
        report = _verify(saved, state, {})
        self.assertEqual(report["zero_factor_layers"], 1)
        self.assertEqual(report["elements"], 15)
        with self.assertRaises(UserError):
            _verify(saved, state, {"step": "3"})
        saved.get_tensor = lambda k: state[k].half()
        with self.assertRaises(UserError):
            _verify(saved, state, {})

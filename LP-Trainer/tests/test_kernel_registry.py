import unittest
from unittest.mock import patch
from types import SimpleNamespace

from lp_trainer.kernels.profile import StepProfile
from lp_trainer.kernels.registry import allows, describe
from lp_trainer.kernels.validation import Dispatch


class RegistryTests(unittest.TestCase):
    def test_capabilities_are_not_measured_launches(self):
        runtime = dict(device="cuda", compute_mode="fast_int8")
        cfg = dict(runtime=runtime, components=dict(base_model="anima", adapter="lora"),
                   training=dict(optimizer="muon"))
        self.assertEqual(describe(cfg)["ffn_gate"], "model")
        self.assertEqual(describe(cfg)["norm_rope"], "candidate")
        cfg["components"].update(base_model="moss_image_sft", adapter="lokr")
        self.assertFalse(allows(cfg, "lora_forward"))
        self.assertTrue(allows(cfg, "int8_decode"))
        runtime["kernel_mode"] = "legacy"
        self.assertFalse(allows(cfg, "int8_decode"))
        runtime["device"] = "cpu"
        self.assertEqual(set(describe(cfg).values()), {"cpu"})

    def test_dispatch_remembers_failures_and_has_a_limit(self):
        a, b = Dispatch(2), Dispatch()
        self.assertTrue(a.accept((1,), lambda: True))
        self.assertFalse(a.accept((2,), lambda: False))
        self.assertFalse(a.accept((2,), lambda: self.fail("repeated")))
        self.assertFalse(a.accept((3,), lambda: self.fail("unbounded")))
        a.skip("rank")
        self.assertEqual(a.summary(), {"signatures": 2, "calls": 5, "used": 1,
                                        "fallbacks": {"mismatch": 2, "limit": 1, "rank": 1}})
        self.assertTrue(b.accept((2,), lambda: True))
        with self.assertRaises(RuntimeError):
            b.accept((9,), lambda: (_ for _ in ()).throw(RuntimeError("kernel")))

    @patch.dict("os.environ", {"LP_KERNEL_PROFILE": "0"})
    def test_profile_is_opt_in_and_aggregates_microbatches_per_update(self):
        cpu = SimpleNamespace(type="cpu")
        self.assertIsNone(StepProfile.optional({}, cpu))
        p = StepProfile(cpu, steps=1)
        self.assertIsNone(p.begin(warmup=True))
        with patch("time.perf_counter", side_effect=[0., .001, .004, .006, .011, .012]):
            self.assertIs(p.begin(), p)
            for name in ("forward", "backward", "forward", "backward"):
                p.mark(name)
            p.end()
            self.assertIsNone(p.begin())
        result = p.report()
        self.assertEqual(result["mean_ms"], {"forward": 3., "backward": 8., "ema": 1.})
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["updates"], 1)
        self.assertEqual(p.report(), result)

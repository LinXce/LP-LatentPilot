import copy
import tempfile
import unittest
from pathlib import Path

from lp_trainer.config import parse, schema
from lp_trainer.files import UserError
from lp_trainer.identity import settings_digest, snapshot_defaults
from lp_trainer.kernels.registry import describe
from lp_trainer.kernels.settings import RUNTIME_FIELDS


class KernelSettingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        (self.base / "data").mkdir()
        self.raw = dict(schema_version=1, data={"directory": "data"},
                        training=dict(optimizer="muon", precision="bf16"),
                        runtime=dict(compute_mode="fast_int8", base_storage="int8"))

    def test_legacy_identity_defaults_and_profiling_switch(self):
        cfg = parse(self.raw, self.base)
        old = copy.deepcopy(cfg)
        del old["training"]["muon_update"]
        for key, field in RUNTIME_FIELDS.items():
            self.assertEqual(old["runtime"].pop(key.split(".")[1]), field.default)
        self.assertEqual(snapshot_defaults(old), cfg)
        self.assertEqual(settings_digest(old), settings_digest(cfg))
        cfg["runtime"]["kernel_profile"] = True
        self.assertEqual(settings_digest(old), settings_digest(cfg))
        cfg["runtime"]["int8_gemm"] = "legacy"
        self.assertNotEqual(settings_digest(old), settings_digest(cfg))

    def test_off_switches_disable_dependent_operators(self):
        self.raw["runtime"].update(int8_gemm="legacy", lora_forward="legacy", ffn_chunk_rows=0, weight_prefetch="off")
        self.raw["training"].update(muon_update="legacy")
        report = describe(parse(self.raw, self.base))
        for name in ("int8_gemm", "muon_update", "lora_forward", "ffn_chunks", "weight_prefetch"):
            self.assertEqual(report[name], "disabled")
        for name in ("ffn_gate", "lora_backward"):
            self.assertEqual(report[name], "forward_disabled")
        self.raw["runtime"].update(lora_forward="auto", ffn_gate_cache=False)
        self.assertEqual(describe(parse(self.raw, self.base))["ffn_gate"], "disabled")

    def test_explicit_incompatible_requests_and_bad_values_have_a_field_name(self):
        for field, value, group, override in (
                ("int8_gemm", "fused", "runtime", dict(compute_mode="fast_bf16")),
                ("lora_backward", "fused", "runtime", {}),
                ("attention_backend", "flash", "runtime", dict(kernel_mode="legacy")),
                ("attention_backend", "not_a_backend", "runtime", {}),
                ("weight_prefetch", "overlap", "runtime", dict(compute_mode="deterministic")),
                ("ffn_chunk_rows", -2, "runtime", {}),
                ("ffn_chunk_rows", 512, "training", dict(gradient_checkpointing=False)),
                ("ffn_chunk_rows", 512, "lora", dict(dropout=.1)),
                ("ffn_chunk_rows", 512, "lora", dict(mod_rank=4)),
                ("ffn_chunk_rows", 512, "components", dict(base_model="anima")),
                ("ffn_chunk_rows", 512, "components", dict(adapter="lokr")),
                ("muon_update", "fused", "training", dict(muon_batch=False)),
                ("muon_update", "fused", "training", dict(optimizer="lion")),
                ("muon_update", "fused", "runtime", dict(kernel_mode="legacy"))):
            with self.subTest(field=field, group=group, override=override):
                raw = copy.deepcopy(self.raw)
                raw["training" if field == "muon_update" else "runtime"][field] = value
                raw.setdefault(group, {}).update(override)
                with self.assertRaisesRegex(UserError, field):
                    parse(raw, self.base)

    def test_manual_large_chunk_limit_and_preferences_are_preserved(self):
        self.raw["runtime"].update(ffn_chunk_rows=123455, weight_prefetch="overlap", attention_backend="efficient",
                                   int8_gemm="fused")
        self.raw["training"]["muon_update"] = "fused"
        parsed = parse(self.raw, self.base)
        for key, val in self.raw["runtime"].items():
            self.assertEqual(parsed["runtime"][key], val)
        self.assertEqual(parsed["training"]["muon_update"], "fused")
        self.assertEqual(schema()["fields"]["runtime.ffn_chunk_rows"]["minimum"], -1)

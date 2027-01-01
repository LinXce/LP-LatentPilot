import copy
import tempfile
import unittest
from pathlib import Path

from lp_trainer.config import parse, schema
from lp_trainer.files import UserError
from lp_trainer.identity import settings_digest, snapshot_defaults, training_identity, verify_identity
from lp_trainer.kernels.registry import describe
from lp_trainer.kernels.settings import RUNTIME_FIELDS


class KernelSettingTests(unittest.TestCase):
    def test_fp8_projection_mode_is_bound_to_resume_and_requires_bf16(self):
        self.check_gemm("fp8_gemm", "fp8")

    def test_grouped_projection_mode_is_bound_to_resume_and_requires_bf16(self):
        self.check_gemm("grouped_gemm", "native")

    def check_gemm(self, key, storage):
        self.raw["runtime"].update(compute_mode="fast_bf16", base_storage=storage)
        source = parse(self.raw, self.base)
        previous = copy.deepcopy(source)
        self.assertEqual(previous["runtime"].pop(key), "off")
        self.assertEqual(snapshot_defaults(previous), source)
        self.assertEqual(settings_digest(previous), settings_digest(source))
        digests = {settings_digest(source)}
        for mode in ("forward", "full"):
            self.raw["runtime"][key] = mode
            cfg = parse(self.raw, self.base)
            self.assertEqual(describe(cfg)[key], "candidate")
            digests.add(settings_digest(cfg))
            saved = dict(training_identity(cfg), data="a" * 64, components={"model": "id"})
            with self.assertRaisesRegex(UserError, f"runtime.{key} 设为 " + mode):
                verify_identity(saved, training_identity(previous), preflight=True, cfg=previous)
        self.assertEqual(len(digests), 3)
        for patch in (dict(kernel_mode="legacy"), dict(compute_mode="deterministic"),
                      dict(compute_mode="fast_int8", base_storage="int8"), {key: "auto"}):
            trial = copy.deepcopy(self.raw)
            trial["runtime"].update(patch)
            with self.assertRaisesRegex(UserError, key):
                parse(trial, self.base)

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
        del old["training"]["adamw_update"]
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

    def test_new_switches_use_enum_values_and_nondefaults_are_bound_to_resume(self):
        for key in ("lokr_mix", "lokr_projection", "norm_rope", "int8_decode", "convrot", "fp8_decode",
                    "adamw_update"):
            with self.subTest(key=key):
                raw = copy.deepcopy(self.raw)
                section = "training" if key == "adamw_update" else "runtime"
                if section == "training":
                    raw["training"]["optimizer"] = "adamw"
                if key.startswith("lokr_"):
                    raw["components"] = {"adapter": "lokr"}
                cfg = parse(raw, self.base)
                self.assertEqual(cfg[section][key], "auto")
                raw[section][key] = "legacy"
                self.assertNotEqual(settings_digest(parse(raw, self.base)), settings_digest(cfg))
                raw[section][key] = "fused"
                with self.assertRaisesRegex(UserError, key):
                    parse(raw, self.base)
        for optimizer in ("muon", "adamw8bit", "lion"):
            self.raw["training"].update(optimizer=optimizer, adamw_update="legacy")
            with self.assertRaisesRegex(UserError, "adamw_update"):
                parse(self.raw, self.base)

    def test_moss_down_and_input_are_opt_in_and_bound_to_resume(self):
        original = parse(self.raw, self.base)
        old = copy.deepcopy(original)
        for key in ("moss_input_fusion", "lora_down", "lora_int8_projections"):
            del old["runtime"][key]
        self.assertEqual(snapshot_defaults(old), original)
        self.assertEqual(settings_digest(old), settings_digest(original))
        self.raw["runtime"].update(lora_down="shared_int8", lora_int8_projections=["v", "q"],
                                   moss_input_fusion=True, kernel_mode="experimental")
        cfg = parse(self.raw, self.base)
        self.assertEqual(cfg["runtime"]["lora_int8_projections"], ["q", "v"])
        for name in ("lora_down", "moss_input"):
            self.assertEqual(describe(cfg)[name], "candidate")
        for key, value in (("lora_int8_projections", []), ("moss_input_fusion", False),
                           ("lora_down", "legacy")):
            altered = copy.deepcopy(cfg)
            altered["runtime"][key] = value
            self.assertNotEqual(settings_digest(cfg), settings_digest(altered))

    def test_int8_split_is_base_lora_only_and_bound_to_resume(self):
        key = "moss_int8_split"
        original = parse(self.raw, self.base)
        old = copy.deepcopy(original)
        self.assertIs(old["runtime"].pop(key), False)
        self.assertEqual(snapshot_defaults(old), original)
        self.assertEqual(settings_digest(old), settings_digest(original))
        for model in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            for method in ("lora", "lokr", "loha", "boft"):
                self.assertEqual("runtime." + key in schema(model, method)["fields"],
                                 (model, method) == ("moss_image_base", "lora"))
        self.raw["runtime"][key] = True
        split = parse(self.raw, self.base)
        self.assertEqual(describe(split)[key], "candidate")
        for src, dst in ((original, split), (split, original)):
            saved = dict(training_identity(src), data="a" * 64, components={"model": "id"})
            with self.assertRaisesRegex(UserError, "runtime.moss_int8_split"):
                verify_identity(saved, training_identity(dst), preflight=True, cfg=dst)
        for section, bad in (("runtime", dict(kernel_mode="legacy")), ("runtime", dict(compute_mode="fast_bf16")),
                             ("lora", dict(dora=True))):
            raw = copy.deepcopy(self.raw)
            raw.setdefault(section, {}).update(bad)
            with self.assertRaisesRegex(UserError, key):
                parse(raw, self.base)

    def test_int8_split_rejects_rotated_or_unverified_layout_before_loading(self):
        from lp_trainer.components.moss_image import MODELS

        self.raw["runtime"]["moss_int8_split"] = True
        cfg = parse(self.raw, self.base)
        dit = dict(dim=3072, ffn_dim=8192, num_layers=42)
        spec = dict(format="int8_tensorwise", rotation=256)
        part = dict(config=dit, quantization={"layers.35.proj.ffn_up_gate.weight": spec})
        with self.assertRaisesRegex(UserError, "ConvRot"):
            MODELS[0].targets(cfg, {"transformer": part}, cfg["lora"])
        part["quantization"] = {}
        dit["dim"] = 1024
        with self.assertRaisesRegex(UserError, "高值通道分离"):
            MODELS[0].targets(cfg, {"transformer": part}, cfg["lora"])

    def test_down_projection_ranks_follow_groups_on_the_same_block(self):
        self.raw["runtime"].update(lora_down="packed_qkv")
        groups = [dict(targets="qv", blocks=[10], rank=16),
                  dict(targets="custom", projections=["k"], blocks=[11], rank=16)]
        self.raw["lora"] = dict(rank=8, groups=groups)
        with self.assertRaisesRegex(UserError, "runtime.lora_down"):
            parse(self.raw, self.base)
        groups[1]["blocks"] = [10]
        groups[1]["rank"] = 32
        with self.assertRaisesRegex(UserError, "runtime.lora_down"):
            parse(self.raw, self.base)
        groups[1]["rank"] = 16
        self.assertEqual(describe(parse(self.raw, self.base))["lora_down"], "candidate")

    def test_moss_lokr_supports_only_input_fusion_and_other_families_neither(self):
        self.raw["components"] = dict(adapter="lokr")
        self.raw["runtime"].update(kernel_mode="experimental", moss_input_fusion=True)
        cfg = parse(self.raw, self.base)
        self.assertEqual(describe(cfg)["moss_input"], "candidate")
        self.assertNotIn("lora_down", cfg["runtime"])
        self.assertNotIn("lora_int8_projections", cfg["runtime"])
        for base in ("anima", "krea2"):
            for adapter in ("lora", "lokr", "loha", "boft"):
                fields = schema(base, adapter)["fields"]
                self.assertFalse({"runtime.lora_down", "runtime.lora_int8_projections",
                                  "runtime.moss_input_fusion"} & fields.keys())

    def test_resume_rejects_a_changed_basis_or_precision_mask(self):
        self.raw["runtime"].update(kernel_mode="experimental", lora_down="shared_int8",
                                   lora_int8_projections=["q", "v"])
        source = parse(self.raw, self.base)
        saved = dict(training_identity(source), data="a" * 64, components={"model": "id"})
        for projections, fusion, error in ((["v", "q"], False, None), (["v"], False, "settings"),
                                            (["q", "v"], True, "runtime.moss_input_fusion")):
            self.raw["runtime"].update(lora_int8_projections=projections, moss_input_fusion=fusion)
            cfg = parse(self.raw, self.base)
            if error:
                with self.assertRaisesRegex(UserError, error):
                    verify_identity(saved, training_identity(cfg), preflight=True, cfg=cfg)
            else:
                verify_identity(saved, training_identity(cfg), preflight=True, cfg=cfg)
        self.raw["runtime"].update(lora_down="packed_qkv", lora_int8_projections=[], moss_input_fusion=False)
        source = parse(self.raw, self.base)
        saved = dict(training_identity(source), data="a" * 64, components={"model": "id"})
        self.raw["runtime"]["lora_down"] = "legacy"
        cfg = parse(self.raw, self.base)
        with self.assertRaisesRegex(UserError, "runtime.lora_down.*packed_qkv"):
            verify_identity(saved, training_identity(cfg), preflight=True, cfg=cfg)

    def test_invalid_projection_policies_fail_before_allocating(self):
        for runtime, lora in (
                (dict(lora_down="packed_qkv"), dict(targets="qv")),
                (dict(lora_down="shared_int8"), dict(rank=8)),
                (dict(lora_down="shared_int8"), dict(dropout=.2)),
                (dict(lora_down="shared_int8", lora_forward="legacy"), {}),
                (dict(lora_down="shared_int8", lora_int8_projections=["v", "v"]), {}),
                (dict(lora_down="shared_int8", lora_int8_projections=["ffn_down"]), dict(targets="qv")),
                (dict(lora_down="shared_int8", lora_int8_projections=[{}]), {}),
                (dict(lora_int8_projections=["q"]), {}),
                (dict(moss_input_fusion=True), {}),
                (dict(moss_input_fusion=True, kernel_mode="experimental"), dict(mod_rank=4))):
            raw = copy.deepcopy(self.raw)
            raw["runtime"].update(runtime)
            raw["lora"] = lora
            with self.subTest(runtime=runtime, lora=lora), self.assertRaisesRegex(UserError, "runtime[.]"):
                parse(raw, self.base)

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

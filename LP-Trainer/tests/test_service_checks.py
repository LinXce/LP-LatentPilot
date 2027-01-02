import copy
import json
import os
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import tomli_w
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None

from lp_service.compiler import compile_branch
from lp_service.errors import Problem
from lp_service.inspection import check_inputs, inspect_branch
from lp_service.modules import MODULES
from lp_service.native import import_native
from lp_service.resources import Roots
from lp_trainer import config
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError
from lp_trainer.validation import preflight
from tests.fixtures import tiny_pipeline


def blocks(flow):
    return {n["id"]: n for n in flow["nodes"]}


class ServiceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = p = Path(temp.name).resolve() / "画布 工作流"
        cls.file = tiny_pipeline(p)
        cls.raw = tomllib.loads(cls.file.read_text(encoding="utf8"))
        for name in ("runs", "empty", "cache"):
            (p / name).mkdir()
        shutil.copytree(p / "data", p / "second")
        from PIL import Image
        (p / "validation").mkdir()
        for i, color in enumerate(("purple", "lime")):
            Image.new("RGB", (64, 64), color).save(p / f"validation/{i}.png")
            (p / f"validation/{i}.txt").write_text(color, encoding="utf8")
        grants = [
            (k, p / v)
            for k, v in [
                ("output", "runs"),
                ("models", "empty"),
                ("models", "model"),
                ("data", "data"),
                ("data", "second"),
                ("data", "validation"),
                ("cache", "cache"),
                ("imports", "."),
            ]
        ]
        cls.roots = Roots(p / "home", grants)
        cls.base = cls.roots.reference(p, ["imports"])

    def test_epoch_schedule_roundtrip(self):
        raw = copy.deepcopy(self.raw)
        del raw["training"]["max_steps"]
        raw["data"] = dict(subsets=[dict(directory="data"), dict(directory="second", repeats=2)],
                           stages=[dict(end_epoch=1, sources=[1], resolution=64),
                                   dict(end_epoch=3, sources=[2], resolution=96)])
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        lookup = blocks(flow)
        self.assertEqual(lookup["dataStage1"]["params"], {"data.end_epoch": 3})
        lookup["train"]["params"]["training.max_steps"] = 50
        flow["edges"].reverse()
        comp = compile_branch(self.roots, flow, "train")
        self.assertEqual(comp.raw["training"]["max_epochs"], 3)
        self.assertNotIn("max_steps", comp.raw["training"])
        self.assertEqual(comp.sources["data.stages.1.end_epoch"], "dataStage1")
        view, _ = inspect_branch(self.roots, comp)
        self.assertEqual([(w["start"], w["end"]) for w in view["plan"]["data_stages"]], [(1, 2), (3, 8)])
        restored = import_native(self.roots, comp.native, self.base)
        self.assertEqual(compile_branch(self.roots, restored, "train").cfg, comp.cfg)
        stage = lookup["dataStage1"]
        stage["params"]["data.end_step"] = 3
        with self.assertRaisesRegex(Problem, "只能选择一个"):
            compile_branch(self.roots, flow, "train")
        del stage["params"]["data.end_epoch"]
        with self.assertRaisesRegex(Problem, "混用"):
            compile_branch(self.roots, flow, "train")

    def test_data_schedule_roundtrip(self):
        raw = copy.deepcopy(self.raw)
        raw["data"] = dict(subsets=[dict(directory="data", caption_format="auto"),
                                    dict(directory="second", caption_format="auto")],
                           stages=[dict(end_step=1, sources=[1], resolution=64),
                                   dict(end_step=4, sources=[2], resolutions=[64, 96])])
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        lookup = blocks(flow)
        self.assertEqual(lookup["dataStage1"]["params"]["data.end_step"], 4)
        lookup["train"]["params"].update({"training.max_epochs": 50, "training.max_steps": 99})
        flow["edges"].reverse()
        comp = compile_branch(self.roots, flow, "train")
        self.assertEqual(comp.cfg["training"]["max_steps"], 4)
        self.assertEqual(comp.cfg["training"]["max_epochs"], 0)
        self.assertEqual([s["end_step"] for s in comp.cfg["data"]["stages"]], [1, 4])
        self.assertEqual(lookup["train"]["params"]["training.max_epochs"], 50)
        view, _ = inspect_branch(self.roots, comp)
        self.assertEqual(view["plan"]["total_steps"], 4)
        self.assertEqual(view["dataset"]["caption_formats"], {"text": 6})
        # Local subset 0 in the second window refers to global subset 1.
        broken = next((self.folder / "second").rglob("*.txt"))
        original = broken.read_bytes()
        try:
            broken.write_text('{"caption":', encoding="utf8")
            with self.assertRaisesRegex(Problem, "第 2 段.*JSON") as bad:
                inspect_branch(self.roots, comp)
            self.assertEqual(bad.exception.info["node"], "set1")
            self.assertEqual(bad.exception.info["field"], "data.caption_format")
        finally:
            broken.write_bytes(original)
        second = lookup["process1"]["params"]
        second.update({"data.bucket_step": 256, "data.buckets": True})
        with self.assertRaisesRegex(Problem, "data.bucket_step") as bad:
            compile_branch(self.roots, flow, "train")
        self.assertEqual(bad.exception.info["node"], "process1")
        self.assertEqual(bad.exception.info["field"], "data.bucket_step")
        second.pop("data.bucket_step")
        second.pop("data.buckets")
        other = compile_branch(self.roots, import_native(self.roots, comp.native), "train")
        self.assertEqual(other.cfg["data"], comp.cfg["data"])
        lookup["dataStage1"]["params"]["data.end_step"] = 1
        with self.assertRaisesRegex(Problem, "重复"):
            compile_branch(self.roots, flow, "train")
        lookup["dataStage1"]["params"]["data.end_step"] = 4
        lookup["dataSchedule"]["params"]["data.stages"] = [{"directory": "not authorized"}]
        with self.assertRaises(Problem):
            compile_branch(self.roots, flow, "train")

    def test_scheduled_data_preview_stats_and_conflicts(self):
        raw = copy.deepcopy(self.raw)
        raw["data"].update(stages=[
            dict(end_step=1, resolution=64),
            dict(end_step=4, resolution=96),
        ])
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        for kind in ("preview", "statistics"):
            flow["nodes"].append(dict(kind=kind, id=kind, params={}, version=1, x=10, y=20))
            flow["edges"].append(dict(source="dataSchedule", target=kind, out="scheduled_data", port="data"))
            report, _ = inspect_branch(self.roots, compile_branch(self.roots, flow, kind, kind), kind)
            self.assertEqual(report["plan"]["total_steps"], 4)
            self.assertEqual(report["dataset"]["image_files"], 3)
            if kind == "preview":
                self.assertEqual([(r["data_start"], r["data_end"]) for r in report["examples"]],
                                 [(1, 1), (2, 4)] * 3)
            else:
                self.assertEqual(report["plan"]["exposure"], 4)
        lookup = blocks(flow)
        lookup["process1"]["params"]["data.max_tokens"] = 128
        with self.assertRaisesRegex(Problem, "共用设置") as conflict:
            compile_branch(self.roots, flow, "train")
        self.assertEqual(conflict.exception.info["node"], "process1")
        self.assertEqual(conflict.exception.info["field"], "data.max_tokens")
        del lookup["process1"]["params"]["data.max_tokens"]
        lookup["process0"]["params"]["data.megapixels"] = 1.
        with self.assertRaisesRegex(Problem, "只能设置一个") as conflict:
            compile_branch(self.roots, flow, "train")
        self.assertEqual(conflict.exception.info["node"], "process0")

    def test_shared_canvas_contract(self):
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())
        self.assertEqual((contract["api"], contract["workflow"]), (1, 1))
        aliases = {
            "@models_pipeline": ("models", "model"),
            "@models_empty": ("models", "empty"),
            "@data_synthetic": ("data", "data"),
            "@output_runs": ("output", "runs"),
        }
        for case in contract["cases"]:
            with self.subTest(case=case["id"]):
                flow = case["flow"]
                for n in flow["nodes"]:
                    for field, value in n["params"].items():
                        if isinstance(value, str) and value.startswith("@"):
                            role, directory = aliases[value]
                            n["params"][field] = self.roots.reference(self.folder / directory, [role])
                if case.get("scope") == "preview":
                    compiled = compile_branch(self.roots, flow, case["target"], case["scope"])
                    report, _ = inspect_branch(self.roots, compiled, case["scope"])
                    self.assertEqual(report["state"], case["state"])
                    self.assertEqual(len(report["examples"]), 6)
                    self.assertEqual(report["examples"][1]["prompt"], "lake")
                    self.assertTrue(report["examples"][1]["flip"])
                    self.assertNotIn("models", report)
                    data = report["effective"]["data"]
                    if case["id"] == "mp_preview":
                        self.assertEqual(data["megapixels"], 0.005123)
                        self.assertEqual(report["sources"]["data.megapixels"], "dataset")
                        self.assertNotIn("resolution", data)
                    else:
                        self.assertEqual(data["resolution"], 64)
                        self.assertNotIn("megapixels", data)
                elif case["state"] == "failed":
                    with self.assertRaises(Problem):
                        self.compile(flow)
                else:
                    compiled = self.compile(flow)
                    report, _ = inspect_branch(self.roots, compiled)
                    self.assertEqual(report["state"], case["state"])
                    self.assertEqual(report["plan"]["total_steps"], 4)
                    if case["id"] == "slider_text":
                        self.assertEqual(report["plan"]["steps_per_epoch"], 1)
                        self.assertEqual(report["dataset"]["image_files"], 0)
                        self.assertEqual(compiled.sources["data.slider_positive"], "slider")
                        self.assertNotIn("slider_negative_dir", compiled.raw["data"])
                    if case["id"] in ("missing_anima", "missing_krea2"):
                        model = case["id"].removeprefix("missing_")
                        method, projection = ("lora", "cross_k") if model == "anima" else ("lokr", "attn_gate")
                        self.assertEqual(compiled.cfg["components"], {"base_model": model, "adapter": method})
                        self.assertEqual(compiled.cfg[method]["projections"], [projection])
                        self.assertEqual(compiled.cfg[method]["blocks"], [0, 27])
                        self.assertEqual(compiled.cfg["training"]["timestep"], "logit_normal")
                        self.assertNotIn("skip_layer", compiled.cfg["sample"])
                    if case["id"] == "fine_control":
                        self.assertEqual(compiled.sources["runtime.kernel_mode"], "kernels")
                        self.assertEqual(report["plan"]["validation_files"], 1)
                        self.assertEqual(report["estimates"]["trainable"], 1856)
                        groups = report["estimates"]["groups"]
                        self.assertEqual([(g["rank"], g["alpha"], g["targets"]) for g in groups],
                                         [(4, 8, 4), (4, 4, 2)])
                        for index in range(2):
                            self.assertEqual(compiled.sources[f"lora.groups.{index}.rank"], "rank")
                        self.assertEqual(compiled.cfg["lora"]["down_init"], "weight_svd_nodc")
                        self.assertEqual(compiled.cfg["lora"]["svd_drop_loud"], 1)
                        self.assertEqual(compiled.cfg["training"]["optimizer"], "muon")
                        self.assertTrue(compiled.cfg["training"]["dynamic_batch_size"])
                        self.assertEqual(compiled.cfg["training"]["gradient_every"], 1)
                        self.assertEqual(self.compile(import_native(self.roots, compiled.native)).cfg,
                                         compiled.cfg)

    def setUp(self):
        self.flow = import_native(self.roots, tomli_w.dumps(self.raw), self.base)

    def compile(self, w=None):
        return compile_branch(self.roots, self.flow if w is None else w, "train")

    def test_slider_data_source_roundtrip_and_conflicts(self):
        from PIL import Image

        minus = self.folder / "slider-minus"
        minus.mkdir()
        for i in range(3):
            Image.new("RGB", (64, 64 + i * 16), "yellow").save(minus / f"{i}.png")
        roots = Roots(self.folder / "slider-home", [(role, self.folder / name) for role, name in (
            ("models", "model"), ("data", "data"), ("data", "slider-minus"),
            ("output", "runs"), ("imports", "."),
        )])
        base = roots.reference(self.folder, ["imports"])
        for mode, options in [
            ("paired", dict(slider_positive_dir="data", slider_negative_dir="slider-minus")),
            ("text", dict(slider_target="sky", slider_positive="red sky", slider_negative="blue sky")),
        ]:
            raw = {**self.raw, "data": dict(slider_mode=mode, resolution=64, **options)}
            flow = import_native(roots, tomli_w.dumps(raw), base)
            self.assertNotIn("set0", blocks(flow))
            self.assertEqual(blocks(flow)["slider"]["params"]["data.slider_mode"], mode)
            compiled = compile_branch(roots, flow, "train")
            self.assertEqual(compiled.sources["data.slider_mode"], "slider")
            report, identity = inspect_branch(roots, compiled)
            self.assertEqual(report["state"], "ready")
            self.assertEqual(report["dataset"]["slider_mode"], mode)
            self.assertEqual(report["dataset"]["pairs"], 3 if mode == "paired" else 0)
            self.assertEqual(report["dataset"]["image_files"], 6 if mode == "paired" else 0)
            self.assertEqual(report["dataset"]["training_files"], report["dataset"]["image_files"])
            if mode == "text":
                self.assertEqual(report["dataset"]["unique_images"], 0)
                self.assertEqual(report["dataset"]["unique_captions"], 3)
                self.assertEqual(report["dataset"]["longest_caption_chars"], len("blue sky"))
            else:
                self.assertEqual(report["dataset"]["training_pairs"], 3)
                self.assertEqual(sum(r["files"] for r in report["dataset"]["resolutions"]), 6)
            self.assertNotIn("directory", tomllib.loads(compiled.native)["data"])
            check_inputs(identity, preflight(compiled.cfg, verify_files=True))
            imported = import_native(roots, compiled.native)
            self.assertEqual(compile_branch(roots, imported, "train").cfg, compiled.cfg)
            flow["nodes"].append(dict(id="preview", kind="preview", version=1, params={}))
            flow["edges"].append(dict(source="dataset", target="preview", out="data", port="data"))
            details, _ = inspect_branch(roots, compile_branch(roots, flow, "preview", "preview"), "preview")
            self.assertEqual(len(details["examples"]), 6 if mode == "paired" else 0)
            flow["nodes"].append(dict(id="more", kind="subset", version=1, params={}))
            flow["edges"].append(dict(source="more", target="dataset", out="subset", port="subset"))
            with self.assertRaisesRegex(Problem, "一个 Slider LoRA"):
                compile_branch(roots, flow, "train")

    def test_optimizer_follows_base_in_sparse_workflows_and_portable_toml(self):
        for model, method in REGISTRY.matrix:
            with self.subTest(model=model, method=method):
                flow = copy.deepcopy(self.flow)
                nodes = blocks(flow)
                nodes["model"]["params"]["components.base_model"] = model
                nodes["adapter"]["params"] = {"components.adapter": method}
                expected = "muon" if model in ("moss_image_base", "moss_image_sft") else "adamw"
                self.assertEqual(config.schema(model, method)["fields"]["training.optimizer"]["default"], expected)
                optimizer = dict(kind="optimizer", id="optimizer", params={}, version=1)
                for present in (False, True):
                    if present:
                        flow["nodes"].append(optimizer)
                        flow["edges"].append(dict(source="optimizer", out="optimizer",
                                                  target="train", port="optimizer"))
                    compiled = self.compile(flow)
                    self.assertEqual(compiled.cfg["training"]["optimizer"], expected)
                    self.assertEqual(compiled.sources["training.optimizer"], "default")
                    self.assertEqual(tomllib.loads(compiled.native)["training"]["optimizer"], expected)
                    self.assertEqual(self.compile(import_native(self.roots, compiled.native)).cfg, compiled.cfg)
                self.assertEqual(optimizer["params"], {})
                for other in ("adamw", "lion", "muon", "adamw8bit", "lion8bit", "adafactor", "prodigy"):
                    optimizer["params"]["training.optimizer"] = other
                    compiled = self.compile(flow)
                    self.assertEqual(compiled.sources["training.optimizer"], "optimizer")
                    self.assertEqual(compiled.cfg["training"]["optimizer"], other)
                    self.assertEqual(self.compile(import_native(self.roots, compiled.native)).cfg, compiled.cfg)
                    if other == "prodigy":
                        self.assertEqual(compiled.cfg["training"]["learning_rate"], 1.)
                        self.assertEqual(tomllib.loads(compiled.native)["training"]["learning_rate"], 1.)

    def test_muon_checkpoint_precision_is_pinned_to_native_and_errors_point_to_override(self):
        modes = {"muon_momentum_precision": "int8", "muon_orthogonalization_precision": "fp32"}
        with tempfile.TemporaryDirectory(dir=self.folder / "runs") as folder:
            (Path(folder) / "state.json").touch()
            raw = dict(self.raw, resume={"state": folder})
            flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
            original = copy.deepcopy(flow)
            header = {"optimizer_name": "muon", "optimizer": modes}
            with patch("lp_trainer.checkpoint.state_header", return_value=header):
                compiled = self.compile(flow)
                portable = tomllib.loads(compiled.native)["training"]
                for key, value in modes.items():
                    self.assertEqual(portable[key], value)
                    self.assertEqual(compiled.cfg["training"][key], value)
                    self.assertEqual(compiled.sources["training." + key], compiled.sources["resume.state"])
                self.assertEqual(flow, original)
                self.assertEqual(self.compile(import_native(self.roots, compiled.native)).cfg, compiled.cfg)
                raw["training"] = dict(raw["training"], muon_momentum_precision="fp32")
                conflicting = import_native(self.roots, tomli_w.dumps(raw), self.base)
                with self.assertRaisesRegex(Problem, "完整续训") as caught:
                    self.compile(conflicting)
                self.assertEqual(caught.exception.info["field"], "training.muon_momentum_precision")
                self.assertEqual(blocks(conflicting)[caught.exception.info["node"]]["kind"], "optimizer")

    def test_native_8bit_aliases_use_one_canonical_choice(self):
        for name in ("adaw8bit", "AdamW8bit", "ADAMW8BIT"):
            text = self.file.read_text(encoding="utf8").replace("[training]", f'[training]\noptimizer = "{name}"')
            flow = import_native(self.roots, text, self.base)
            self.assertEqual(blocks(flow)["optimizer"]["params"]["training.optimizer"], "adamw8bit")
            self.assertEqual(self.compile(flow).cfg["training"]["optimizer"], "adamw8bit")

    @staticmethod
    def expand(w, host, kind, key=None):
        key = key or kind
        values = blocks(w)[host]["params"]
        params = {k: values.pop(k) for k in MODULES[kind].fields if k in values}
        w["nodes"].append(dict(id=key, kind=kind, version=1, params=params))
        w["edges"].append(dict(source=key, out=kind, target=host, port=kind))
        return params

    def test_expanded_graph_is_lossless_for_both_models_and_methods(self):
        for base, adapter in REGISTRY.matrix:
            with self.subTest(base=base, adapter=adapter):
                raw = copy.deepcopy(self.raw)
                raw["components"] = dict(base_model=base, adapter=adapter)
                if adapter != "lora":
                    raw.pop("lora", None)
                    raw[adapter] = {"block_size": 4} if adapter == "boft" else {"rank": 4}
                raw["data"].pop("resolution", None)
                raw["data"].update(resolutions=[96, 64, 96], bucket_step=32)
                raw["model"].update({k: "model/" + k for k in ("transformer", "vae", "text_encoder", "tokenizer")})
                raw["data"].update(flip=True, caption_format="fixed", fixed_caption="test", buckets=True,
                                   validation_split=0.25, validation_every=2, validation_limit=1)
                raw["training"].update(
                    loss="huber", huber_delta=0.3, weighting="none", timestep="uniform",
                    ema_window=0.1, schedule="polynomial", lr_power=2., warmup_steps=2, batch_size=1,
                    warmup_start_ratio=0.1, weight_decay=0.02, max_grad_norm=0.7,
                    adapter_precision="fp32", gradient_every=2,
                )
                raw["training"].update(optimizer="muon", muon_batch=True, muon_update="legacy",
                                       muon_momentum_precision="int8", muon_orthogonalization_precision="fp32")
                if adapter in ("lora", "lokr"):
                    raw[adapter].update(rank_dropout=0.1)
                if adapter != "boft":
                    raw[adapter].update(module_dropout=0.15)
                raw["output"].update(precision="fp16", export_ema=False)
                raw["runtime"].update(cache_dir="cache/enc", ram_cache_mib=120, kernel_mode="auto",
                                      kernel_profile=True, lora_forward="legacy", lora_backward="legacy",
                                      lokr_mix="legacy", lokr_projection="legacy", norm_rope="legacy",
                                      int8_decode="legacy", convrot="legacy", fp8_decode="legacy",
                                      int8_gemm="legacy", ffn_chunk_rows=0, ffn_gate_cache=False,
                                      attention_backend="auto", weight_prefetch="off")
                raw["sample"] = dict(prompts=["sky"], negative_prompt="text", at_end=True)
                w = import_native(self.roots, tomli_w.dumps(raw), self.base)
                before = self.compile(w)
                for kind, part in MODULES.items():
                    if part.host=="new_lora" or kind == "prompts":
                        continue  # Dedicated LoRA creation is checked separately.
                    host = "set0" if part.host == "subset" else part.host
                    self.assertTrue(self.expand(w, host, kind), kind)
                after = self.compile(w)
                self.assertEqual((after.native, after.cfg, after.key), (before.native, before.cfg, before.key))
                for key, kind in (("runtime.kernel_profile", "kernels"), ("runtime.lora_backward", "lora_kernel"),
                                  ("runtime.int8_gemm", "int8_kernel"), ("runtime.ffn_gate_cache", "ffn_kernel"),
                                  ("runtime.norm_rope", "norm_kernel"), ("runtime.convrot", "int8_kernel"),
                                  ("runtime.int8_decode", "int8_kernel"), ("runtime.fp8_decode", "int8_kernel"),
                                  ("runtime.lokr_mix", "lora_kernel"), ("runtime.lokr_projection", "lora_kernel"),
                                  ("runtime.attention_backend", "attention_kernel"),
                                  ("training.muon_update", "muon_kernel"), ("runtime.weight_prefetch", "transfer"),
                                  ("training.muon_momentum_precision", "muon_kernel"),
                                  ("training.muon_orthogonalization_precision", "muon_kernel")):
                    self.assertEqual(after.sources[key], kind)
                self.assertEqual(after.sources["training.huber_delta"], "loss")
                self.assertEqual(after.sources["training.warmup_start_ratio"], "warmup")
                self.assertEqual(after.sources["training.lr_power"], "schedule")
                self.assertEqual(after.sources["training.adapter_precision"], "dtypes")
                self.assertEqual(after.sources["training.weight_decay"], "update_limits")
                self.assertEqual(after.sources["output.precision"], "output")
                self.assertEqual(after.sources["output.export_ema"], "output")
                self.assertFalse(after.cfg["output"]["export_ema"])
                self.assertEqual(after.sources["data.flip"], "augment")
                self.assertEqual(after.sources["data.resolutions"], "buckets")
                self.assertEqual(after.sources["data.bucket_step"], "buckets")
                self.assertEqual(after.cfg["data"]["resolutions"], [64, 96])
                self.assertNotIn("resolution", after.cfg["data"])
                self.assertEqual(self.compile(import_native(self.roots, after.native)).cfg, after.cfg)
                model = compile_branch(self.roots, w, "model", "model")
                self.assertEqual(model.sources["model.transformer"], "dit")
                self.assertEqual(model.cfg["model"], after.cfg["model"])

    def test_memory_policy_survives_native_and_graph_roundtrip_without_rewriting_manual_values(self):
        raw = copy.deepcopy(self.raw)
        raw["runtime"].update(device="cuda", low_vram=True, vae_encode_cpu=True, offload_blocks=1, auto_offload=False,
                              activation_offload=False, activation_cache_mib=256, vae_tiling=False)
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        original = copy.deepcopy(flow)
        compiled = self.compile(flow)
        report, identity = inspect_branch(self.roots, compiled)
        self.assertEqual(flow, original)
        self.assertEqual(report["sources"]["runtime.low_vram"], "runtime")
        self.assertEqual(report["effective"], compiled.cfg)
        self.assertEqual(report["estimates"]["offloaded_blocks"], 2)
        self.assertEqual(identity["config"], compiled.key)
        r = compiled.cfg["runtime"]
        self.assertTrue(r["activation_offload"] and r["auto_offload"] and r["vae_tiling"])
        self.assertEqual(r["activation_cache_mib"], 0)
        self.assertTrue(tomllib.loads(compiled.native)["runtime"]["low_vram"])
        self.assertTrue(tomllib.loads(compiled.native)["runtime"]["vae_encode_cpu"])
        self.assertEqual(self.compile(import_native(self.roots, compiled.native)).cfg, compiled.cfg)
        self.expand(flow, "runtime", "precision")
        self.assertEqual(self.compile(flow).cfg, compiled.cfg)
        self.expand(flow, "runtime", "cache")
        split = self.compile(flow)
        self.assertEqual(split.sources["runtime.vae_encode_cpu"], "cache")
        self.assertEqual(split.cfg, compiled.cfg)
        blocks(flow)["runtime"]["params"]["runtime.low_vram"] = False
        regular = self.compile(flow)
        self.assertNotEqual(regular.key, compiled.key)
        self.assertEqual(regular.cfg["runtime"]["activation_cache_mib"], 256)
        self.assertTrue(regular.cfg["runtime"]["vae_encode_cpu"])
        self.assertFalse(regular.cfg["runtime"]["auto_offload"])

    def test_policy_has_one_owner_and_accepts_a_legacy_inline_precision(self):
        precision = self.expand(self.flow, "runtime", "precision")
        precision["runtime.kernel_mode"] = "experimental"
        inline = self.compile()
        self.assertEqual(inline.sources["runtime.kernel_mode"], "precision")
        policy = self.expand(self.flow, "precision", "kernels")
        split = self.compile()
        self.assertEqual((split.cfg, split.native, split.key), (inline.cfg, inline.native, inline.key))
        self.assertEqual(split.sources["runtime.kernel_mode"], "kernels")
        for target in ("runtime", "precision"):
            params = blocks(self.flow)[target]["params"]
            params["runtime.kernel_mode"] = "legacy"
            with self.assertRaisesRegex(Problem, "重复设置") as exc:
                self.compile()
            self.assertEqual(exc.exception.info["node"], target)
            del params["runtime.kernel_mode"]
        policy["runtime.kernel_mode"] = "invalid"
        with self.assertRaises(Problem) as exc:
            self.compile()
        self.assertEqual(exc.exception.info["node"], "kernels")

    def test_accelerated_subnodes_keep_one_source_and_route_conflicts(self):
        raw = copy.deepcopy(self.raw)
        raw["runtime"].update(device="cuda", compute_mode="fast_int8", int8_gemm="fused", attention_backend="cudnn",
                              kernel_profile=True, weight_prefetch="overlap", ffn_chunk_rows=2112, moss_int8_split=True)
        raw["training"].update(precision="bf16", optimizer="muon", muon_update="fused", gradient_checkpointing=True)
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        before = self.compile(flow)
        for kind in ("precision", "kernels", "int8_kernel", "ffn_kernel", "attention_kernel", "transfer", "muon_kernel"):
            self.expand(flow, MODULES[kind].host, kind)
        after = self.compile(flow)
        self.assertEqual((before.native, before.key, before.cfg), (after.native, after.key, after.cfg))
        self.assertEqual(tomllib.loads(after.native)["runtime"]["ffn_chunk_rows"], 2112)
        self.assertTrue(blocks(flow)["int8_kernel"]["params"]["runtime.moss_int8_split"])
        self.assertTrue(tomllib.loads(after.native)["runtime"]["moss_int8_split"])
        self.assertEqual(tomllib.loads(after.native)["training"]["muon_update"], "fused")
        for host in ("runtime", "precision", "kernels"):
            params = blocks(flow)[host]["params"]
            params["runtime.int8_gemm"] = "legacy"
            with self.assertRaisesRegex(Problem, "重复设置") as problem:
                self.compile(flow)
            self.assertEqual(problem.exception.info["node"], host)
            del params["runtime.int8_gemm"]
        blocks(flow)["ffn_kernel"]["params"]["runtime.ffn_chunk_rows"] = -2
        with self.assertRaises(Problem) as problem:
            self.compile(flow)
        self.assertEqual(problem.exception.info["node"], "ffn_kernel")

    def test_statistics_and_plan_preview_are_read_only_and_match_submission(self):
        w = self.flow
        def connect(key, kind, upstream):
            w["nodes"].append(dict(id=key, kind=kind, params={}, version=1))
            for port, source in upstream.items():
                w["edges"].append(dict(source=source, target=key, out=port, port=port))
        batch = self.expand(w, "train", "batch")
        batch.update({"training.batch_size": 4, "training.dynamic_batch_size": True,
                      "training.max_batch_tokens": 34})
        connect("stats","statistics",{"data":"dataset","base":"model","batch":"batch"})
        connect("plan","plan_preview",{"metrics":"train"})
        reports = []
        for k,scope in (("stats","statistics"),("plan","plan_preview"),("train","train")):
            comp = compile_branch(self.roots,w,k,scope)
            result, identity = inspect_branch(self.roots,comp,scope)
            self.assertEqual(result["state"],"ready")
            self.assertEqual(result["plan"]["peak_tokens"],34)
            self.assertEqual(result["token_stats"]["p95"],5)
            if k!="train":
                self.assertNotIn("native",result)
            reports.append((result,identity))
        self.assertEqual(reports[1][0]["plan"], reports[2][0]["plan"])
        self.assertEqual(reports[2][0]["models"]["projections"], {
            "count": 12, "source": {"FP32": 12}, "text_source": {"FP32": 7},
            "loaded": {"FP32": 12}, "quantized": 0, "preserved": 0,
        })
        base, _ = inspect_branch(self.roots, compile_branch(self.roots, w, "model", "model"), "model")
        self.assertEqual(base["models"]["projections"], {"count": 12, "source": {"FP32": 12},
                                                          "text_source": {"FP32": 7}})
        self.assertEqual(reports[1][1]["data"], reports[2][1]["data"])
        self.assertEqual(reports[1][0]["plan"]["exposure"],12)
        self.assertEqual(reports[0][0]["dataset"]["resolution_count"],3)
        statistics = reports[0][0]["plan"]
        self.assertEqual(statistics["total_steps"], statistics["steps_per_epoch"])
        self.assertEqual(statistics["exposure"], statistics["examples"])
        self.assertEqual(statistics["total_epochs"], 1)
        self.assertNotIn("models",reports[0][0])
        w["edges"] = [e for e in w["edges"] if not (e["target"]=="stats" and e["port"]=="base")]
        with self.assertRaisesRegex(Problem,"连接底模"):
            inspect_branch(self.roots, compile_branch(self.roots,w,"stats","statistics"), "statistics")
        w["edges"] = [e for e in w["edges"] if not (e["target"]=="stats" and e["port"]=="batch")]
        stats,_ = inspect_branch(self.roots,compile_branch(self.roots,w,"stats","statistics"),"statistics")
        self.assertNotIn("token_stats",stats)

    def test_native_groups_share_inputs_round_trip_and_reject_overlap(self):
        raw = copy.deepcopy(self.raw)
        raw["lora"] = dict(rank=4, alpha=4., up_lr_ratio=2., mod_rank=2, groups=[
            dict(targets="attention", blocks=[1], learning_rate=0.00003),
            dict(targets="ffn", blocks=[0, 1], rank=2, alpha=5.)
        ])
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        nodes = blocks(flow)
        self.assertEqual(nodes["adapter"]["kind"], "new_lora")
        self.assertEqual(nodes["group0"]["kind"], "layer_group")
        a = self.compile(flow)
        self.expand(flow, "group0", "layers")
        flow["nodes"].append(dict(id="v", kind="value", version=1,
                                  params={"lora.rank": nodes["group1"]["params"].pop("lora.rank")}))
        flow["edges"].append(dict(source="v", out="value", target="group1", port="value"))
        b = self.compile(flow)
        self.assertEqual(a.cfg, b.cfg)
        self.assertEqual(b.sources["lora.groups.1.rank"], "v")
        self.assertEqual(b.sources["lora.groups.0.targets"], "layers")
        self.assertEqual(a.cfg, self.compile(import_native(self.roots, b.native)).cfg)
        report, _ = inspect_branch(self.roots, b, "train")
        groups = report["estimates"]["groups"]
        self.assertEqual([(g["index"], g["targets"], g["rank"]) for g in groups],
                         [(1, 4, 4), (2, 4, 2), (0, 1, 2)])
        self.assertEqual(groups[0]["learning_rate"], 0.00003)
        self.assertEqual(groups[1]["learning_rate"], a.cfg["training"]["learning_rate"])
        self.assertEqual(sum(g["trainable"] for g in groups), report["estimates"]["trainable"])
        nodes["group1"]["params"]["lora.targets"] = "qv"
        with self.assertRaisesRegex(Problem, "第 1 和第 2 组重复选择第 1 层的 q"):
            self.compile(flow)
        nodes["group1"]["params"]["lora.targets"] = "ffn"
        nodes["adapter"]["params"]["lora.blocks"] = []
        with self.assertRaisesRegex(Problem, "独立训练范围"):
            self.compile(flow)
        nodes["adapter"]["params"] = {"lora.groups": []}
        with self.assertRaisesRegex(Problem, "不能设置"):
            self.compile(flow)

    def test_layer_scope_and_shared_batch(self):
        flow = self.flow
        nodes = blocks(flow)
        a = nodes["adapter"]
        a["kind"] = "new_lora"
        a["params"].pop("components.adapter", None)
        self.expand(flow, "adapter", "layers").update({
            "lora.targets": "custom", "lora.projections": ["v", "ffn_down"], "lora.blocks": [1],
        })
        self.expand(flow, "train", "batch")
        flow["nodes"].append(dict(id="shared", kind="value", version=1, params={"training.batch_size": 2}))
        flow["edges"].append(dict(source="shared", out="value", target="batch", port="value"))
        result = self.compile()
        self.assertEqual(result.sources["training.batch_size"], "shared")
        self.assertEqual(result.cfg["training"]["batch_size"], 2)
        self.assertEqual(self.compile(import_native(self.roots, result.native)).cfg, result.cfg)
        selection = REGISTRY.resolve(result.cfg)
        layout = selection.layout(result.cfg, {"transformer": {"config": dict(num_layers=2, dim=32, ffn_dim=48)}})
        self.assertEqual(list(layout), ["layers.1.proj.v", "layers.1.proj.ffn_down"])
        for option in ([], ["v", "v"], ["unknown"]):
            bad = copy.deepcopy(flow)
            blocks(bad)["layers"]["params"]["lora.projections"] = option
            with self.assertRaisesRegex(Problem, "projections"):
                self.compile(bad)
        nodes["train"]["params"]["training.batch_size"] = 3
        with self.assertRaisesRegex(Problem, "重复设置"):
            self.compile()
        del nodes["train"]["params"]["training.batch_size"]
        for value in ({"lora.rank": 1}, {"training.batch_size": 0}, {}, {"model.root": "@dir"}):
            blocks(flow)["shared"]["params"] = value
            with self.assertRaises(Problem):
                self.compile()

    def test_modules_reject_conflicting_fields_and_wrong_owners(self):
        params = self.expand(self.flow, "train", "loss")
        params["training.loss"] = "mae"
        self.assertEqual(self.compile().cfg["training"]["loss"], "mae")
        blocks(self.flow)["train"]["params"]["training.weighting"] = "eps"
        with self.assertRaisesRegex(Problem, "重复设置"):
            self.compile()
        del blocks(self.flow)["train"]["params"]["training.weighting"]
        params["training.batch_size"] = 10
        with self.assertRaises(Problem) as error:
            self.compile()
        self.assertEqual(error.exception.info["node"], "loss")
        del params["training.batch_size"]
        self.flow["edges"][-1]["port"] = "noise"
        with self.assertRaisesRegex(Problem, "端口类型不匹配"):
            self.compile()

    def test_dataset_names_follow_the_source_processing_boundary(self):
        from lp_service.catalog import capabilities, catalog

        nodes = capabilities()["nodes"]
        for source, target, port, title in (
            ("caption", "subset", "caption", "文本标签"),
            ("subset", "dataset", "subset", "数据集"),
            ("dataset", "train", "data", "训练数据"),
            ("dataset", "preview", "data", "训练数据"),
            ("dataset", "statistics", "data", "训练数据"),
        ):
            output = next(p for p in nodes[source]["outputs"] if p["id"] == port)
            socket = next(p for p in nodes[target]["inputs"] if p["id"] == port)
            self.assertEqual((output["label"], socket["label"]), (title, title))
        self.assertEqual(nodes["caption"]["title"], "文本标签")
        self.assertEqual(nodes["subset"]["title"], "数据集")
        self.assertEqual(nodes["dataset"]["title"], "数据集处理")
        for model, method in REGISTRY.matrix:
            fields = catalog(model, method)["fields"]
            for key in ("directory", "caption_format", "fixed_caption", "caption_extension"):
                self.assertEqual(fields["data." + key]["owner"], "subset")
            for key in ("resolution", "megapixels", "buckets", "max_tokens"):
                self.assertEqual(fields["data." + key]["owner"], "dataset")

    def test_mp_config_round_trip_preview_and_single_owner(self):
        raw = copy.deepcopy(self.raw)
        raw["data"].pop("resolution")
        raw["data"]["megapixels"] = 0.065537
        w = import_native(self.roots, tomli_w.dumps(raw), self.base)
        inline = self.compile(w)
        self.assertEqual(inline.sources["data.megapixels"], "dataset")
        self.assertNotIn("resolution", inline.cfg["data"])
        self.assertNotIn("resolution", tomllib.loads(inline.native)["data"])
        self.assertEqual(self.compile(import_native(self.roots, inline.native)).cfg, inline.cfg)
        params = self.expand(w, "dataset", "buckets")
        self.assertEqual(self.compile(w).cfg, inline.cfg)
        self.assertEqual(self.compile(w).sources["data.megapixels"], "buckets")
        mp = params.pop("data.megapixels")
        w["nodes"].append(dict(id="size", kind="value", version=1, params={"data.megapixels": mp}))
        w["edges"].append(dict(source="size", out="value", target="buckets", port="value"))
        w["nodes"].append(dict(id="see", kind="preview", version=1, params={}))
        w["edges"].append(dict(source="dataset", target="see", port="data", out="data"))
        c = self.compile(w)
        self.assertEqual(c.cfg, inline.cfg)
        self.assertEqual(c.sources["data.megapixels"], "size")
        result, _ = inspect_branch(self.roots, compile_branch(self.roots, w, "see", "preview"), "preview")
        self.assertEqual(result["state"], "ready")
        self.assertEqual(result["effective"]["data"]["megapixels"], mp)
        self.assertEqual(result["sources"]["data.megapixels"], "size")
        self.assertNotIn("data.resolution", result["sources"])
        params["data.resolution"] = 128
        with self.assertRaisesRegex(Problem, "只能设置一个"):
            self.compile(w)
        raw["data"]["resolution"] = 128
        with self.assertRaisesRegex(UserError, "只能设置一个"):
            import_native(self.roots, tomli_w.dumps(raw), self.base)
        del params["data.resolution"]
        blocks(w)["size"]["params"] = {"data.resolution": 128}
        result, _ = inspect_branch(self.roots, compile_branch(self.roots, w, "see", "preview"), "preview")
        self.assertEqual(result["sources"]["data.resolution"], "size")
        self.assertNotIn("data.megapixels", result["sources"])

    def test_different_subset_expansion_orders_produce_identical_toml(self):
        raw = copy.deepcopy(self.raw)
        raw["data"] = dict(resolution=64, repeats=3, subsets=[
            dict(directory="data", caption_format="fixed", fixed_caption="first", flip=True),
            dict(directory="second", repeats=1, caption_format="fixed", fixed_caption="second", flip=True),
        ])
        w = import_native(self.roots, tomli_w.dumps(raw), self.base)
        before = self.compile(w)
        self.expand(w, "set0", "caption", "words0")
        self.expand(w, "set0", "augment", "flip0")
        self.expand(w, "set1", "augment", "flip1")
        self.expand(w, "set1", "caption", "words1")
        after = self.compile(w)
        self.assertEqual((after.cfg, after.key), (before.cfg, before.key))
        self.assertEqual(after.native, before.native)
        self.assertEqual(after.sources["data.subsets.0.flip"], "flip0")
        self.assertEqual(after.sources["data.subsets.1.flip"], "flip1")

    def test_data_preview_uses_subset_scoped_modules_and_no_model(self):
        raw = copy.deepcopy(self.raw)
        raw["data"] = dict(resolution=64, subsets=[
            dict(directory="data", caption_format="fixed", fixed_caption="first", flip=True),
            dict(directory="second", caption_format="fixed", fixed_caption="second"),
        ])
        w = import_native(self.roots, tomli_w.dumps(raw), self.base)
        self.expand(w, "set0", "caption", "words0")
        self.expand(w, "set1", "caption", "words1")
        self.expand(w, "set0", "augment")
        w["edges"].append(dict(source="augment", target="set1", port="augment", out="augment"))
        c = self.compile(w)
        self.assertEqual(c.sources["data.subsets.1.flip"], "augment")
        self.assertEqual(c.sources["data.subsets.1.fixed_caption"], "words1")
        self.assertEqual([s["fixed_caption"] for s in c.cfg["data"]["subsets"]], ["first", "second"])
        w["nodes"].append(dict(id="see", kind="preview", version=1, params={}))
        w["edges"].append(dict(source="dataset", target="see", port="data", out="data"))
        blocks(w)["model"]["params"]["model.root"] = "invalid"
        c = compile_branch(self.roots, w, "see", "preview")
        result, _ = inspect_branch(self.roots, c, "preview")
        self.assertEqual(result["state"], "ready")
        self.assertNotIn("models", result)
        self.assertNotIn("native", result)
        self.assertEqual(len(result["examples"]), 6)
        self.assertEqual([x["flip"] for x in result["examples"][:2]], [False, True])
        self.assertEqual(result["examples"][0]["prompt"], "first")
        self.assertTrue(result["examples"][0]["jpeg"].startswith("/9j/"))
        self.assertEqual(result["dataset"]["image_files"], 6)
        with self.assertRaises(Problem):
            compile_branch(self.roots, w, "see", "train")
        blocks(w)["words1"]["params"].pop("data.fixed_caption")
        with self.assertRaises(Problem) as error:
            compile_branch(self.roots, w, "see", "preview")
        self.assertEqual(error.exception.info["node"], "words1")
        self.assertEqual(error.exception.info["field"], "data.fixed_caption")
        self.assertIn("数据集 2 · 固定提示词不能为空", str(error.exception))
        # Renaming the UI must not rewrite a user's caption or the native keys.
        blocks(w)["words1"]["params"]["data.fixed_caption"] = "我写的字幕和数据子集"
        restored = compile_branch(self.roots, w, "see", "preview")
        self.assertEqual(restored.cfg["data"]["subsets"][1]["fixed_caption"], "我写的字幕和数据子集")

    def test_catalog_round_trips_with_and_without_overrides(self):
        for model, method in REGISTRY.matrix:
            for configured in (False, True):
                with self.subTest(pair=(model, method, configured)):
                    raw = {
                        "schema_version": 1,
                        "components": {"base_model": model, "adapter": method},
                        "model": {"root": "model", "cache_dir": "cache/models"},
                        "data": {"directory": "data"},
                        "runtime": {"cache_dir": "cache/encode"},
                        "output": {"parent": "runs"},
                    }
                    if configured:
                        raw["training"] = dict(
                            loss="huber",
                            huber_delta=0.25,
                            max_epochs=5,
                            ema_window=0.1,
                            precision="fp32",
                            seed=129,
                            schedule="linear",
                            min_lr_ratio=0.1,
                        )
                        raw["data"].update(caption_format="fixed", fixed_caption="x", max_tokens=8192)
                        raw.update(sample=dict(prompts=["red"], use_ema=True, at_end=True))
                        raw[method] = {"blocks": [0, 1]}
                        if method != "boft":
                            raw[method]["rank"] = 0 if method == "lokr" else 4
                    orig = self.folder / "source.toml"
                    orig.write_text(tomli_w.dumps(raw), encoding="utf8")
                    expected = config.load(orig)
                    w = import_native(self.roots, orig.read_text(encoding="utf8"), self.base)
                    first = self.compile(w)
                    self.assertEqual(first.cfg, expected)
                    again = self.compile(import_native(self.roots, first.native))
                    self.assertEqual(again.cfg, expected)
                    self.assertEqual(again.native, first.native)
                    self.assertNotIn("max_steps", first.native)
                    self.assertNotIn("huber_delta", first.native if not configured else "")

    def test_branch_order_and_other_targets(self):
        c = self.compile()
        w = self.flow
        w["nodes"].append(dict(id="future", kind="unknown", version=9, params={}))
        w["nodes"].append(dict(id="other", kind="train", version=1, params={}))
        w["edges"].append(dict(source="future", target="other", port="a", out="b"))
        w["nodes"][0].update(x=910, label="moved")
        self.assertEqual(c.key, self.compile().key)
        with self.assertRaises(Problem):
            compile_branch(self.roots, w, "other")
        for field, bad in [("source", "gone"), ("port", "not_port"), ("out", "bogus")]:
            invalid = copy.deepcopy(w)
            invalid["edges"][0][field] = bad
            with self.assertRaises(Problem):
                self.compile(invalid)
        for link in (w["edges"][0], dict(source="train", target="model", port="base", out="base")):
            with self.assertRaises(Problem):
                self.compile({**w, "edges": [*w["edges"], link]})
        with self.assertRaises(Problem):
            self.compile({**w, "format": 2})
        with self.assertRaises(Problem):
            self.compile({**w, "edges": []})

    def test_validation_subset_is_roundtrippable_and_cannot_leak(self):
        raw = copy.deepcopy(self.raw)
        raw["data"] = dict(resolution=64, validation_every=0, validation_limit=1, subsets=[
            dict(directory="validation", validation_only=True, flip=True, repeats=5),
            dict(directory="data"),
        ])
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        self.assertTrue(blocks(flow)["set0"]["params"]["data.validation_only"])
        compiled = self.compile(flow)
        self.assertEqual(compiled.cfg, self.compile(import_native(self.roots, compiled.native)).cfg)
        report, _ = inspect_branch(self.roots, compiled)
        self.assertEqual(report["plan"]["examples"], 3)
        self.assertEqual(report["plan"]["validation_files"], 2)
        self.assertEqual(report["dataset"]["validation_examples"], 1)
        self.assertEqual(report["dataset"]["examples_per_subset"], [0, 3])
        blocks(flow)["dataset"]["params"]["data.validation_split"] = .1
        with self.assertRaisesRegex(Problem, "不能同时"):
            self.compile(flow)
        blocks(flow)["dataset"]["params"].pop("data.validation_split")
        blocks(flow)["set1"]["params"]["data.validation_only"] = True
        with self.assertRaisesRegex(Problem, "至少保留"):
            self.compile(flow)
        raw["data"]["subsets"][0]["directory"] = "second"
        other = import_native(self.roots, tomli_w.dumps(raw), self.base)
        with self.assertRaisesRegex((Problem, UserError), "内容相同"):
            inspect_branch(self.roots, self.compile(other))

    def test_experiment_field_limits(self):
        for host, key, value in (("dataset", "data.validation_split", 1.),
                                 ("dataset", "data.validation_limit", -1),
                                 ("dataset", "data.validation_every", 2.5),
                                 ("train", "training.gradient_every", -1),
                                 ("train", "training.gradient_top_k", 17)):
            flow = copy.deepcopy(self.flow)
            blocks(flow)[host]["params"][key] = value
            with self.subTest(key=key), self.assertRaises(Problem):
                self.compile(flow)

    def test_ordered_subsets_inherit_without_overwriting(self):
        raw = copy.deepcopy(self.raw)
        raw["data"] = dict(
            resolution=64, repeats=2, subsets=[{"directory": "second"}, {"directory": "data", "repeats": 1}]
        )
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        comp = self.compile(flow)
        self.assertEqual(comp.cfg, self.compile(import_native(self.roots, comp.native)).cfg)
        info, _ = inspect_branch(self.roots, comp)
        self.assertEqual(info["dataset"]["examples_per_subset"], [6, 3])
        flow["edges"].reverse()
        info, _ = inspect_branch(self.roots, self.compile(flow))
        self.assertEqual(info["dataset"]["examples_per_subset"], [3, 6])
        by_id = blocks(flow)
        by_id["set0"]["params"]["data.directory"] = by_id["set1"]["params"]["data.directory"]
        with self.assertRaisesRegex(Problem, "重复"):
            self.compile(flow)

    def test_preserve_long_text_and_reject_conflicts(self):
        n = blocks(self.flow)
        for count in (0, 4097, 8192):
            n["dataset"]["params"]["data.max_tokens"] = count
            self.assertEqual(self.compile().cfg["data"]["max_tokens"], count)
        for key, v in [
            ("training.max_epochs", 5),
            ("training.huber_delta", 4),
            ("training.max_steps", 0),
            ("training.max_steps", True),
            ("output.directory", "x"),
            ("training.unknown", 4),
        ]:
            w = copy.deepcopy(self.flow)
            blocks(w)["train"]["params"][key] = v
            with self.assertRaises(Problem) as caught:
                self.compile(w)
            self.assertEqual(caught.exception.info["node"], "train")
        for key in ("fixed", "layout_json"):
            n["set0"]["params"].update({"data.caption_format": key, "data.flip": True})
            with self.assertRaises(Problem):
                self.compile()

    def test_no_fallback_for_bad_inputs_and_no_resume_downgrade(self):
        for path in ("", "not-a-binding", self.base + "/../model", self.base):
            blocks(self.flow)["model"]["params"]["model.root"] = path
            with self.assertRaises(Problem):
                self.compile()
        for body in ("[resume]\nstate='missing'", "[extra]\nhello=1"):
            with self.assertRaises(ValueError):
                import_native(self.roots, tomli_w.dumps(self.raw) + "\n" + body, self.base)

    def test_missing_model_never_downloads_or_creates_run(self):
        n = blocks(self.flow)["model"]
        n["params"]["model.root"] = self.roots.reference(self.folder / "empty", ["models"])
        with (
            patch.dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"),
            patch("lp_trainer.models.discovery.download", side_effect=AssertionError("network")),
        ):
            for offline, cap, expected in [
                (True, 0, "blocked"),
                (False, 0.5, "blocked"),
                (False, 0, "download"),
            ]:
                n["params"].update({"model.offline": offline, "model.max_download_gib": cap})
                result, _ = inspect_branch(self.roots, self.compile())
                self.assertEqual(result["state"], expected)
                self.assertTrue(result["models"]["missing"])
                self.assertGreater(result["models"]["download_bytes"], 2**30)
        self.assertFalse(list((self.folder / "runs").iterdir()))
        self.assertFalse(list((self.folder / "home/cache").iterdir()))

    def test_derive_from_svd_only_disconnects_the_target_initialization(self):
        from lp_service.history import _from_weights

        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())
        example = next(item["flow"] for item in contract["cases"] if item["id"] == "fine_control")
        for shared in (False, True):
            flow = copy.deepcopy(example)
            if shared:
                flow["nodes"].append(dict(id="other", kind="train", params={}, version=1))
                flow["edges"].append(dict(source="adapter", out="adapted", target="other", port="adapted"))
            _from_weights(flow, "train")
            links = flow["edges"]
            new = next(e["source"] for e in links if e["port"] == "adapted" and e["target"] == "train")
            self.assertEqual([e["port"] for e in links if e["target"] == new], ["base", "group", "group"])
            self.assertEqual(blocks(flow)[new]["params"], {"lora.up_lr_ratio": 2})
            if shared:
                self.assertNotEqual(new, "adapter")
                self.assertEqual([e for e in links if e["target"] == "adapter"],
                                 [e for e in example["edges"] if e["target"] == "adapter"])
            else:
                self.assertEqual(new, "adapter")

    def test_custom_calibration_is_bound_to_preflight_and_prepared_run(self):
        import numpy as np
        from safetensors.numpy import save_file

        from lp_trainer.run import prepare

        filename = self.folder / "empty" / "calibration.safetensors"
        self.addCleanup(filename.unlink, missing_ok=True)
        stats = np.arange(32, dtype=np.float32)
        save_file({"layers.0.proj.q": stats}, filename)
        raw = copy.deepcopy(self.raw)
        raw["lora"].update(down_init="weight_svd", svd_drop_loud=1, targets="custom",
                           blocks=[0], projections=["q"], channel_stats="empty/calibration.safetensors")
        branch = self.compile(import_native(self.roots, tomli_w.dumps(raw), self.base))
        _, identity = inspect_branch(self.roots, branch)
        self.assertEqual(set(identity["adapter_sources"]), {"channel_stats"})
        check_inputs(identity, preflight(branch.cfg, verify_files=True))
        with tempfile.TemporaryDirectory() as directory:
            cfg = copy.deepcopy(branch.cfg)
            cfg["output"]["directory"] = str(Path(directory) / "changed")
            run = prepare(cfg)
            save_file({"layers.0.proj.q": stats + 1}, filename)
            with self.assertRaisesRegex(UserError, "初始化文件"):
                check_inputs(identity, preflight(branch.cfg, verify_files=True))
            with self.assertRaisesRegex(UserError, "初始化文件"):
                with run.stage("train"):
                    self.fail("changed initialization file used")

    def test_live_progress_visible_while_file_is_open_and_identity_is_unchanged(self):
        import threading

        from lp_service.checks import Checks
        from lp_trainer.files import sha256

        _, expected = inspect_branch(self.roots, self.compile())
        checks = Checks(self.roots)
        reading, release = threading.Event(), threading.Event()

        def observe(path, *, on_read):
            def chunk(size):
                on_read(size)
                reading.set()
                if not release.wait(10):
                    raise AssertionError("read did not resume")
            return sha256(path, on_read=chunk)

        with (patch("lp_trainer.models.inventory._LARGE", 1),
              patch("lp_trainer.models.inventory.sha256", side_effect=observe)):
            try:
                key = checks.begin({"flow": self.flow, "target": "train"})["id"]
                self.assertTrue(reading.wait(10))
                view = checks.get(key)["view"]
                self.assertEqual(view["state"], "checking")
                self.assertEqual(view["progress"]["type"], "model_reading")
                self.assertLess(view["progress"]["bytes"], view["progress"]["total"])
                # Closing the service cancels pending checks. Explicitly release
                # this read and wait for publication before testing the identity.
                done = checks._pending[key][1]
                release.set()
                done.result(10)
            finally:
                release.set()
                checks.close()
        record = checks.get(key)
        self.assertEqual(record["view"]["state"], "ready")
        self.assertEqual(record["identity"], expected)

    def test_real_check_pins_content_and_has_no_side_effects(self):
        c = self.compile()
        with patch("lp_trainer.models.discovery.download", side_effect=AssertionError("network")):
            info, identity = inspect_branch(self.roots, c)
        self.assertEqual(info["plan"]["steps_per_epoch"], 2)
        self.assertEqual(info["plan"]["total_steps"], 4)
        self.assertEqual(info["models"]["download_bytes"], 0)
        self.assertEqual(info["sources"]["lora.rank"], "adapter")
        parsed = preflight(c.cfg, verify_files=True)
        check_inputs(identity, parsed)
        with self.assertRaises(UserError):
            check_inputs({**identity, "hashes": dict.fromkeys(identity["hashes"], "different")}, parsed)
        parsed.samples[0]["prompt"] = "x"
        with self.assertRaises(UserError):
            check_inputs(identity, parsed)
        self.assertFalse(list((self.folder / "runs").iterdir()))

    def test_inherited_subset_reset_and_location(self):
        data = copy.deepcopy(self.raw)
        data["data"].pop("directory")
        data["data"].update(repeats=6, subsets=[{"directory": "data"}, {"directory": "second"}])
        flow = import_native(self.roots, tomli_w.dumps(data), self.base)
        self.assertEqual(self.compile(flow).raw["data"]["subsets"][1].keys(), {"directory"})
        p = blocks(flow)["set1"]["params"]
        del p["data.repeats"]
        compiled = self.compile(flow)
        self.assertEqual(compiled.cfg["data"]["subsets"][1]["repeats"], 1)
        self.assertEqual(compiled.cfg["data"]["repeats"], 6)
        p.update({"data.caption_format": "layout_json", "data.flip": True})
        with self.assertRaises(Problem) as err:
            self.compile(flow)
        self.assertEqual(err.exception.info["node"], "set1")
        self.assertEqual(err.exception.info["field"], "data.flip")

    def test_negative_condition_depends_on_template_and_guidance(self):
        raw = copy.deepcopy(self.raw)
        raw.update(sample=dict(prompts=["blue"], guidance=3, skip_layer=-1))
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        with self.assertRaisesRegex(Problem, "negative_prompt") as err:
            inspect_branch(self.roots, self.compile(flow))
        self.assertEqual(err.exception.info["node"], "prompts")
        blocks(flow)["sample"]["params"]["sample.guidance"] = 1.0
        result, _ = inspect_branch(self.roots, self.compile(flow))
        self.assertEqual(result["state"], "ready")

    def test_disabled_sampling_roundtrips_with_both_prompts_and_skips_model_checks(self):
        raw = copy.deepcopy(self.raw)
        rows = [dict(prompt="a lake", width=64, height=80)]
        raw["sample"] = dict(enabled=False, prompts=rows, negative_prompt="noise", guidance=3.,
                             at_start=True, at_end=True, every_steps=1, every_epochs=1, skip_layer=-1)
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        self.assertIs(blocks(flow)["sample"]["params"]["sample.enabled"], False)
        compiled = self.compile(flow)
        self.assertEqual(compiled.sources["sample.enabled"], "sample")
        self.assertEqual(compiled.cfg["sample"]["prompts"], rows)
        self.assertEqual(compiled.cfg["sample"]["negative_prompt"], "noise")
        self.assertEqual(self.compile(import_native(self.roots, compiled.native)).cfg, compiled.cfg)
        blocks(flow)["prompts"]["params"]["sample.negative_prompt"] = ""
        result, _ = inspect_branch(self.roots, self.compile(flow))
        self.assertEqual(result["state"], "ready")
        blocks(flow)["sample"]["params"]["sample.enabled"] = True
        with self.assertRaisesRegex(Problem, "negative_prompt"):
            inspect_branch(self.roots, self.compile(flow))

    def test_connected_empty_start_is_always_blocked(self):
        for kind in ("state", "weights"):
            flow = copy.deepcopy(self.flow)
            flow["nodes"].append(dict(kind=kind, id=kind, version=1, params={}))
            flow["edges"].append(dict(target="train", port="initial", source=kind, out=kind))
            with self.assertRaises(Problem) as error:
                self.compile(flow)
            self.assertEqual(error.exception.info["node"], kind)
            self.assertEqual(error.exception.info["field"], "resume." + kind)

    def test_inactive_native_sampling_and_missing_node_are_distinct(self):
        raw = copy.deepcopy(self.raw)
        raw["sample"] = dict(at_end=False, width=80, height=96)
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        params = blocks(flow)["sample"]["params"]
        sample = self.compile(flow).cfg["sample"]
        self.assertEqual((sample["width"], sample["height"], sample["prompts"]), (80, 96, []))
        params["sample.every_steps"] = 1
        with self.assertRaisesRegex(Problem, "sample.prompts"):
            self.compile(flow)
        params.clear()
        with self.assertRaisesRegex(Problem, "请连接"):
            self.compile(flow)

    def test_sample_and_checkpoint_are_downstream_with_separate_prompt_rows(self):
        raw = copy.deepcopy(self.raw)
        spec = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["training_sinks"]
        raw["training"].update({key.split(".")[1]: value for key, value in spec["checkpoint"].items()})
        rows = spec["prompts"]
        raw.update(sample=dict(prompts=rows, negative_prompt="noise", every_steps=1))
        flow = import_native(self.roots, tomli_w.dumps(raw), self.base)
        links = {e["port"]: (e["source"], e["target"]) for e in flow["edges"]}
        for sink in spec["ports"]:
            self.assertEqual(links[sink], ("train", sink))
        self.assertEqual(links["prompts"], ("prompts", "sample"))
        compiled = self.compile(flow)
        self.assertEqual(compiled.cfg["sample"]["prompts"], rows)
        self.assertEqual(compiled.sources["training.checkpoint_every"], "checkpoint")
        self.assertEqual(compiled.sources["sample.prompts"], "prompts")
        self.assertEqual(tomllib.loads(compiled.native)["sample"]["prompts"], rows)
        self.assertEqual(self.compile(import_native(self.roots, compiled.native)).cfg, compiled.cfg)
        for row in ([], [""], [dict(prompt="x", width=64)], [dict(rows[0], height=77)],
                    [dict(rows[0], width=True)], [dict(rows[0], extra="x")]):
            blocks(flow)["prompts"]["params"]["sample.prompts"] = row
            with self.subTest(row=row), self.assertRaises(Problem) as issue:
                self.compile(flow)
            self.assertEqual(issue.exception.info["node"], "prompts")
        original = blocks(flow)["prompts"]["params"]
        original["sample.prompts"] = ["a", "b"]
        blocks(flow)["sample"]["params"].update(original)
        flow["nodes"] = [n for n in flow["nodes"] if n["kind"] != "prompts"]
        flow["edges"] = [e for e in flow["edges"] if e["port"] != "prompts"]
        edge = next(e for e in flow["edges"] if e["port"] == "sample")
        edge.update(source="sample", target="train")
        self.assertEqual(self.compile(flow).cfg["sample"]["prompts"], ["a", "b"])

    def test_downstream_output_and_legacy_input_compile_identically(self):
        current = self.compile()
        flow = copy.deepcopy(self.flow)
        edge = next(e for e in flow["edges"] if e["port"] == "output")
        self.assertEqual((edge["source"], edge["target"]), ("train", "output"))
        self.assertGreater(blocks(flow)["output"]["x"], blocks(flow)["train"]["x"])
        edge.update(source="output", target="train")
        original = copy.deepcopy(flow)
        old = self.compile(flow)
        self.assertEqual(flow, original)
        self.assertEqual(old.key, current.key)
        self.assertEqual(old.native, current.native)
        self.assertEqual(old.sources, current.sources)
        for broken in ({"target": "missing"}, {"port": "other"}, {"out": "other"}):
            bad = dict(source="train", target="output", port="output", out="output")
            bad.update(broken)
            with self.subTest(broken=broken), self.assertRaisesRegex(Problem, "「保存」"):
                self.compile({**flow, "edges": [*flow["edges"], bad]})
        flow["edges"].append(dict(source="train", target="output", port="output", out="output"))
        with self.assertRaisesRegex(Problem, "重复"):
            self.compile(flow)
        flow["edges"] = [e for e in flow["edges"] if e["port"] != "output"]
        with self.assertRaisesRegex(Problem, "「保存」") as missing:
            self.compile(flow)
        self.assertEqual(missing.exception.info["node"], "train")
        self.assertEqual(missing.exception.info["port"], "output")

    def test_downstream_outputs_keep_branch_paths_and_shared_values_separate(self):
        w = self.flow
        nodes = blocks(w)
        other = dict(nodes["output"], id="out_b", params={**nodes["output"]["params"],
                                                          "output.name": "branch-b"})
        w["nodes"].extend([dict(nodes["train"], id="b"), other,
                           dict(id="interval", kind="value", version=1, params={"training.save_every": 3})])
        w["edges"].extend([{**e, "target": "b"} for e in w["edges"] if e["target"] == "train"])
        w["edges"].append(dict(source="interval", target="out_b", out="value", port="value"))
        edge = dict(source="b", target="out_b", port="output", out="output")
        w["edges"].append(edge)
        first = self.compile()
        with self.assertRaisesRegex(Problem, "重复设置"):
            compile_branch(self.roots, w, "b")
        other["params"].pop("training.save_every")
        second = compile_branch(self.roots, w, "b")
        self.assertNotEqual(first.cfg["output"]["name"], "branch-b")
        self.assertEqual(second.cfg["output"]["name"], "branch-b")
        self.assertEqual(second.cfg["training"]["save_every"], 3)
        self.assertEqual(second.sources["training.save_every"], "interval")
        self.assertNotIn("out_b", first.branch.order)
        self.assertNotIn("train", second.branch.order)
        w["edges"].append(dict(source="b", target="output", port="output", out="output"))
        with self.assertRaisesRegex(Problem, "只能连接一个"):
            compile_branch(self.roots, w, "b")
        self.assertEqual(self.compile().key, first.key)
        w["edges"].remove(edge)
        other["params"].pop("output.parent")
        shared = compile_branch(self.roots, w, "b")
        self.assertEqual(shared.cfg["output"], first.cfg["output"])
        self.assertNotIn("interval", shared.branch.order)
        self.assertNotIn("b", self.compile().branch.order)

    def test_branch_isolation_with_separate_bad_target(self):
        w = self.flow
        w["nodes"].append(dict(id="b", kind="train", version=1, params={"training.max_steps": 0}))
        # Both see the same inputs but only b has an invalid explicit parameter.
        w["edges"].extend([{**e, "target": "b"} for e in w["edges"] if e["target"] == "train"])
        w["edges"].append(dict(source="b", target="output", port="output", out="output"))
        self.assertEqual(self.compile(w).cfg["training"]["max_steps"], 4)
        with self.assertRaises(Problem) as error:
            compile_branch(self.roots, w, "b")
        self.assertEqual(error.exception.info["node"], "b")

    def test_missing_registered_roots_stay_missing_on_restart(self):
        home = self.folder / "missing-default"
        roots = Roots(home)
        refs = {r["role"]: r["ref"] for r in roots.describe()}
        for role in ("cache", "output"):
            (home / role).rmdir()
        again = Roots(home)
        self.assertFalse(any(r["available"] for r in again.describe()))
        for role in ("cache", "output"):
            self.assertFalse((home / role).exists())
            with self.assertRaises(Problem):
                again.resolve(refs[role], (role,), must_exist=False)
        with self.assertRaises(Problem):
            again.default_cache("encoding")

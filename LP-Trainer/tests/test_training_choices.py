"""Training suggestions use read-only local inputs. No real jobs, CUDA or network."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_service.compiler import compile_branch
from lp_service.errors import Problem
from lp_service.inspection import inspect_branch
from lp_service.projection_choices import adjustment
from lp_service.native import import_native
from lp_service.resources import Roots
from lp_service.store import Store
from lp_service.training_choices import hardware, preview
from lp_trainer.optimizer_spec import BNB_VERSION
from tests.fixtures import tiny_pipeline

CARD = dict(name="local", capability=[8, 9], total_mib=16000, free_mib=500)


class Advice(unittest.TestCase):
    def test_projection_conflicts_are_limited_to_actual_incompatibilities(self):
        fast = dict(compute_mode="fast_int8", base_storage="int8")
        clean = {"INT8": 5, "INT8 ConvRot": 7, "FP16": 8}
        self.assertIsNone(adjustment(clean, fast, "auto"))
        self.assertIsNone(adjustment({"NVFP4": 5}, dict(compute_mode="fast_bf16"), "auto"))
        manual = dict(compute_mode="fast_bf16", fp8_gemm="full", nvfp4_forward=True)
        self.assertEqual(adjustment({"NVFP4": 4}, manual, "auto")["values"], {"runtime.fp8_gemm": "off"})
        self.assertEqual(adjustment({"FP8 E4M3": 4}, manual, "auto")["values"], {"runtime.nvfp4_forward": False})
        self.assertIsNone(adjustment({"NVFP4": 3, "BF16": 1}, dict(manual, base_storage="fp8"), "auto"))
        self.assertIsNone(adjustment({}, fast, "auto"))
        for key in ("NVFP4", "W4A8 ConvRot", "W6A8 ConvRot", "FP8 E4M3", "FP8 E5M2"):
            choice = adjustment({key: 7, "INT8": 4}, fast, "speed")
            self.assertIn(key, choice["message"])
            self.assertEqual(choice["values"], {"runtime.compute_mode": "fast_bf16", "runtime.base_storage": "native"})
            mixed = adjustment({**clean, key: 4}, fast, "speed")
            self.assertEqual(mixed["values"], {"runtime.compute_mode": "fast_bf16"})
        native = dict(fast, base_storage="native")
        self.assertEqual(adjustment(clean, native, "precision")["values"], {"runtime.compute_mode": "fast_bf16"})
        self.assertEqual(adjustment(clean, native, "auto")["values"], {"runtime.base_storage": "int8"})
        for runtime in (fast, native):
            split = dict(runtime, moss_int8_split=True)
            self.assertIsNone(adjustment({"INT8": 1}, split, "auto"))
            self.assertEqual(adjustment({"INT8 ConvRot": 12}, split, "speed")["values"],
                             {"runtime.moss_int8_split": False})

    def test_family_precision_and_memory_ceiling(self):
        cases = (
            ("moss_image_base", "BF16", "auto", "fast_int8", "int8"),
            ("moss_image_sft", "INT8 ConvRot", "auto", "fast_int8", "native"),
            ("moss_image_base", "FP8 E4M3", "auto", "fast_bf16", "native"),
            ("moss_image_sft", "NVFP4", "memory", "fast_bf16", "native"),
            ("anima", "FP8 E5M2", "speed", "fast_bf16", "native"),
            ("anima", "INT8", "speed", "fast_int8", "int8"),
            ("anima", "BF16", "auto", "fast_bf16", "native"),
            ("anima", "FP16", "memory", "fast_int8", "int8"),
            ("krea2", "FP32", "precision", "fast_bf16", "native"),
            ("krea2", "INT8", "auto", "fast_int8", "native"),
        )
        with patch("lp_service.training_choices.bnb_version", return_value=None):
            for base, fmt, strategy, mode, storage in cases:
                with self.subTest(base=base, fmt=fmt, strategy=strategy):
                    r = hardware(base, {fmt: 12}, {}, CARD, strategy)
                    self.assertEqual(r["values"]["runtime.compute_mode"], mode)
                    self.assertEqual(r["values"].get("runtime.base_storage"), storage)
                    self.assertEqual(r["optimizer"], "muon" if base.startswith("moss") else "adamw")
                    self.assertEqual(r["budget_mib"], CARD["total_mib"])
            v = hardware("moss_image_base", {"FP8 E5M2": 1, "INT8": 15, "FP16": 3}, {}, CARD, "speed")
            self.assertEqual(v["values"]["runtime.compute_mode"], "fast_bf16")
            self.assertEqual(v["values"]["runtime.base_storage"], "native")

    def test_explicit_float_storage_survives_speed_recommendations(self):
        for storage in ("fp16", "bf16"):
            runtime = {"runtime.base_storage": storage}
            for base in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
                values = hardware(base, {"BF16": 9, "INT8": 3}, runtime, CARD, "speed")["values"]
                self.assertEqual(values["runtime.compute_mode"], "fast_bf16")
                self.assertNotIn("runtime.base_storage", values)

    def test_keep_explicit_floating_source_quantization(self):
        for storage, key in (("fp8", "fp8_gemm"), ("nvfp4", "nvfp4_forward")):
            runtime = {"runtime.base_storage": storage}
            formats = {"BF16": 9, "INT8": 3}
            chosen = hardware("moss_image_base", formats, runtime, CARD, "speed")
            self.assertEqual(chosen["values"]["runtime.compute_mode"], "fast_bf16")
            self.assertNotIn("runtime.base_storage", chosen["values"])
            self.assertNotIn("runtime." + key, chosen["values"])
            active = {key: "full" if storage == "fp8" else True, "base_storage": storage,
                      "compute_mode": "fast_bf16"}
            self.assertIsNone(adjustment(formats, active, "speed"))

    def test_dont_choose_unavailable_optimizer_or_hardware(self):
        r = {"runtime.vram_budget_gib": 8, "runtime.offload_blocks": 5}
        for version in (None, "other", BNB_VERSION):
            with patch("lp_service.training_choices.bnb_version", return_value=version):
                result = hardware("anima", {"BF16": 1}, r, CARD, "custom")
                self.assertEqual(result["budget_mib"], 8192)
                self.assertEqual(result["optimizer"], "adamw8bit" if version == BNB_VERSION else "adamw")
                self.assertEqual(result["values"]["acceleration"], "auto")
                self.assertNotIn("runtime.auto_offload", result["values"])
                self.assertNotIn("runtime.offload_blocks", result["values"])
        for device, card, strategy, low in (("cpu", CARD, "auto", False), ("cuda", None, "speed", False),
                ("cuda", CARD, "auto", True), ("cuda", CARD, "compatible", False),
                ("cuda", {**CARD, "capability": [7, 5]}, "auto", False)):
            v = hardware("moss_image_base", {"FP16": 4}, {"runtime.device": device, "runtime.low_vram": low},
                         card, strategy)
            self.assertEqual(v["values"], {})
        self.assertFalse(hardware("anima", {}, {}, CARD, "auto")["values"])


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.p = p = Path(temp.name).resolve()
        cls.native = tiny_pipeline(p).read_text(encoding="utf8")
        (p / "runs").mkdir()

    def setUp(self):
        p = self.p
        self.home = p / self._testMethodName
        self.roots = Roots(self.home, [("output", p / "runs"), ("models", p / "model"),
                                      ("data", p / "data"), ("imports", p)])
        self.store = Store(self.home)
        flow = import_native(self.roots, self.native, self.roots.reference(p, ["imports"]))
        self.body = {"flow": flow, "target": flow["target"]}
        self.nodes = {n["kind"]: n for n in flow["nodes"]}
        self.config = compile_branch(self.roots, **self.body).cfg
        self.n = 0

    def add(self, changes=None, *, state="succeeded", live=False, steps=55, resume=0):
        cfg = copy.deepcopy(self.config)
        cfg["data"].update(changes or {})
        self.n += 1
        job = self.store.enqueue(f"request-{self.n:012}", "digest",
                                 dict(config=cfg, target="train", flow=self.body["flow"], start_step=resume,
                                      identity={"engine": "test"}, plan=dict(total_steps=100)))
        with self.store.connection(True) as db:
            db.execute("UPDATE runs SET status=?, result=?, created=? WHERE id=?",
                       (state, json.dumps({"metrics": {"updated": steps}}), self.n, job))
            if live:
                db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (job, 1234, 10, "live", "{}"))
        return job

    def get(self):
        return preview(self.roots, self.store, self.body)

    def test_preflight_and_choices_offer_same_fix_before_hashing(self):
        rt = self.nodes["runtime"]
        rt["params"].update({"runtime.device": "cuda", "training.precision": "bf16",
                             "runtime.compute_mode": "fast_int8", "runtime.base_storage": "native"})
        original = copy.deepcopy(self.body)
        with patch("lp_service.devices.accelerator", return_value=CARD):
            selected = self.get()
            self.assertTrue(selected["adjustment"])
            self.assertEqual(selected["values"], {"runtime.base_storage": "int8"})
            comp = compile_branch(self.roots, **self.body)
            with patch("lp_trainer.models.inventory._hashes", side_effect=AssertionError("must fail before hashing")):
                with self.assertRaises(Problem) as problem:
                    inspect_branch(self.roots, comp)
            self.assertEqual(self.body, original)
            err = problem.exception.info
            self.assertEqual(err["code"], "projection_conflict")
            self.assertEqual(err["adjustment"], selected["values"])
            self.assertEqual((err["field"], err["node"]), ("runtime.base_storage", rt["id"]))
            rt["params"].update(err["adjustment"])
            result, identity = inspect_branch(self.roots, compile_branch(self.roots, **self.body))
            self.assertEqual(result["state"], "ready")
            self.assertEqual(result["models"]["projections"]["quantized"], 12)
            self.assertTrue(identity["hashes"])

    def test_compile_after_local_header_selection_without_modifying_draft(self):
        self.nodes["runtime"]["params"].update({"runtime.device": "cuda", "training.precision": "bf16"})
        original = copy.deepcopy(self.body)
        with patch("lp_service.devices.accelerator", return_value=CARD):
            v = self.get()
        self.assertEqual(self.body, original)
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["run_tools"]["choices"]
        self.assertEqual(set(self.body), set(contract["request"]))
        self.assertEqual(set(v), set(contract["fields"]))
        self.assertEqual(v["formats"], {"FP32": 12})
        self.assertEqual(v["values"]["runtime.compute_mode"], "fast_int8")
        self.assertNotIn(str(self.p), str(v))
        changes = v["values"].copy()
        self.nodes["runtime"]["acceleration"] = changes.pop("acceleration")
        self.nodes["runtime"]["params"].update(changes)
        with patch("lp_service.devices.accelerator", return_value=CARD):
            compiled = compile_branch(self.roots, **self.body)
        self.assertEqual(compiled.cfg["runtime"]["compute_mode"], "fast_int8")
        self.assertEqual(compiled.cfg["runtime"]["base_storage"], "int8")

    def test_missing_model_does_not_force_any_download_or_gpu_detection(self):
        self.nodes["model"]["params"] = {"model.root": "@not_granted/model", "model.offline": False}
        with patch("lp_service.devices.accelerator", side_effect=AssertionError):
            result = self.get()
        self.assertFalse(result["formats"])
        self.assertFalse(result["values"])
        self.assertEqual(result["base"], "moss_image_base")
        self.assertEqual(result["optimizer"], "muon")
        self.assertIsNone(result["previous"])
        with self.assertRaises(Problem):
            preview(self.roots, self.store, {**self.body, "commit": True})

    def test_recent_complete_same_path_only_and_bounded_scan(self):
        self.assertIsNone(self.get()["previous"])
        job = self.add()
        self.add(state="stopped")
        self.add(live=True)
        self.add(steps=0)
        self.add(resume=3)
        self.add({"resolution": 512})
        self.add({"directory": str(self.p / "elsewhere")})
        self.add({"slider_mode": "text"})
        self.add({"megapixels": 1.024})
        self.add({"validation_only": True})
        output = self.get()
        self.assertEqual(output["previous"]["id"], job)
        self.assertEqual(output["previous"]["steps"], 55)
        self.assertNotIn(str(self.p), str(output))
        self.assertEqual(set(output["previous"]), {"id", "steps", "optimizer", "name"})
        for _ in range(7):
            self.add(state="stopped")
        self.assertEqual(self.get()["previous"]["id"], job)
        for _ in range(16):
            self.add({"resolution": 512})
        self.assertIsNone(self.get()["previous"])

    def test_starred_pool_is_separate_deduplicated_and_respects_recursive_scope(self):
        old = self.add()
        for _ in range(16):
            self.add({"resolution": 512})
        newer = self.add()
        wrong = self.add({"recursive": not self.config["data"]["recursive"]})
        with self.store.connection(True) as db:
            for key in (old, newer, wrong):
                db.execute("INSERT INTO run_annotations VALUES(?,1,'never-share-this-note',1)", (key,))
        ctx = self.get()
        self.assertEqual(ctx["previous"]["id"], newer)
        self.assertEqual([r["id"] for r in ctx["matches"]], [newer, old])
        self.assertTrue(all(r["starred"] and r["steps"] == 55 for r in ctx["matches"]))
        self.assertEqual(ctx["matches"][0]["rank"], self.config["lora"]["rank"])
        self.assertRegex(ctx["matches"][0]["snapshot_digest"], "^[0-9a-f]{64}$")
        self.assertEqual(ctx["matches"][0]["lr"], self.config["training"]["learning_rate"])
        self.assertNotIn(str(self.p), str(ctx))
        self.assertNotIn("never-share-this-note", str(ctx))

    def test_deleted_history_is_no_longer_suggested(self):
        from lp_service import history_delete

        old = self.add()
        newer = self.add()
        selection = {"ids": [newer]}
        check = history_delete.preview(self.store, selection)
        history_delete.remove(self.store, {"selection": selection, "confirm": check["digest"]})
        self.assertEqual([m["id"] for m in self.get()["matches"]], [old])

    def test_explicit_mp_and_subset_list_match_without_reading_images(self):
        self.nodes["dataset"]["params"].pop("data.resolution")
        self.nodes["dataset"]["params"]["data.megapixels"] = .64
        folder = self.config["data"]["directory"]
        self.add({"megapixels": .64, "subsets": [{"directory": folder}]})
        self.add({"megapixels": .64, "subsets": [{"directory": folder}, {"directory": folder + "x"}]})
        self.assertTrue(self.get()["previous"])
        self.nodes["dataset"]["params"]["data.megapixels"] = .65
        self.assertIsNone(self.get()["previous"])

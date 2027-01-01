import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import tomli_w  # noqa: F401
except ImportError:
    raise unittest.SkipTest("tuning API requires service") from None

from lp_service.compiler import compile_branch
from lp_service.errors import Problem
from lp_service.resources import Roots
from lp_service.store import Store
from lp_service.tuning import Tuner
from lp_trainer.tuning import (
    FIELDS,
    MEASURE,
    WARMUP,
    candidates,
    dispatch_issue,
    probe_config,
    recommend,
    refinement,
    workload,
)
from tests.fixtures import tiny_pipeline


class Tuning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name).resolve()
        tiny_pipeline(cls.base)
        home = cls.base / "service"
        roots = cls.roots = Roots(home)
        cls.store = Store(home)
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())
        cls.contract = contract["local_tuning"]
        cls.flow = next(item["flow"] for item in contract["cases"] if item["id"] == "valid")
        nodes = {n["id"]: n["params"] for n in cls.flow["nodes"]}
        nodes["model"]["model.root"] = roots.add("models", cls.base / "model")
        nodes["subset"]["data.directory"] = roots.add("data", cls.base / "data")
        nodes["output"].pop("output.parent")

    def setUp(self):
        self.tuner = Tuner(self.store, self.roots)
        self.addCleanup(self.tuner.close)
        self.body = {"flow": copy.deepcopy(self.flow), "target": self.flow["target"], **self.contract["request"]}

    def wait(self, job):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            result = self.tuner.get(job["id"])
            if result["phase"] in ("complete", "canceled", "failed"):
                return result
            time.sleep(0.1)
        self.fail("timeout")

    def test_batch_and_timeline(self):
        for bad in ({"effective_batch": True}, {"effective_batch": 0}, {"effective_batch": 65},
                    {"effective_batch": 4, "optimize": True}, {"goal": "invalid"},
                    {"effective_batch": 4, "goal": "memory"}, {"profile": 1}):
            with self.assertRaises(Problem):
                self.tuner.start({**self.body, **bad})
        nodes = {n["id"]: n["params"] for n in self.body["flow"]["nodes"]}
        nodes["subset"]["data.repeats"] = 4
        body = dict(self.body, effective_batch=4, goal="balanced", profile=True)
        job = self.wait(self.tuner.start(body))
        self.assertEqual(job["phase"], "complete", job)
        self.assertEqual(job["original_training"]["gradient_accumulation_steps"], 2)
        self.assertEqual(job["work"]["effective_batch"], 4)
        self.assertIsNotNone(job["recommended"], job)
        self.assertEqual([(r["batch"], r["accumulation"]) for r in job["results"]], [(1, 4), (2, 2), (4, 1)])
        self.assertFalse(self.tuner.measurements)
        for row in job["results"]:
            self.assertNotIn("error", row)
            self.assertAlmostEqual(row["images_per_sec"], 4 * row["it_per_sec"])
            self.assertEqual(row["timeline"]["updates"], MEASURE)
            self.assertEqual(row["timeline"]["skipped"], WARMUP)
            self.assertTrue({"forward", "backward", "data", "optimizer"} <= row["timeline"]["mean_ms"].keys())
        changed = {"target": body["target"], "flow": body["flow"], "candidate": "batch_2"}
        with self.assertRaises(Problem):
            self.tuner.validate(job["id"], changed)
        nodes["train"]["training.batch_size"] = 2
        self.assertTrue(self.tuner.validate(job["id"], changed)["valid"])
        nodes["train"]["training.seed"] = 1
        with self.assertRaises(Problem):
            self.tuner.validate(job["id"], changed)

    def test_planner_and_guards(self):
        self.assertEqual(self.contract["fields"], list(FIELDS))
        self.assertEqual((self.contract["warmup"], self.contract["measured"]), (WARMUP, MEASURE))
        with self.assertRaises(Problem):
            compile_branch(self.roots, self.flow, self.flow["target"])
        cfg = compile_branch(self.roots, self.flow, self.flow["target"], tuning=True).cfg
        original = copy.deepcopy(cfg)
        items = candidates(cfg)
        self.assertEqual([c["id"] for c in items], ["current", "prefetch"])
        self.assertEqual(original, cfg)
        for change in ({"path": "x"}, {"four_bit": 1}, {"multi_bucket": 1}, {"optimize": 1},
                       {"optimize": True}, {"fast": True}, {"four_bit": True}, {"target": "x"}):
            with self.assertRaises(Problem):
                self.tuner.start({**self.body, **change})
        with patch("lp_service.tuning.occupied", return_value=True), self.assertRaises(Problem):
            self.tuner.start(self.body)
        cfg["runtime"].update(device="cuda", compute_mode="deterministic")
        cfg["training"]["precision"] = "bf16"
        self.assertNotIn("bf16", {c["id"] for c in candidates(cfg)})
        self.assertIn("bf16", {c["id"] for c in candidates(cfg, fast=True)})
        cfg["runtime"].update(compute_mode="fast_int8")
        self.assertNotIn("nvfp4", {c["id"] for c in candidates(cfg)})
        self.assertIn("nvfp4", {c["id"] for c in candidates(cfg, four_bit=True)})
        cfg["runtime"]["low_vram"] = True
        self.assertNotIn("activations", {c["id"] for c in candidates(cfg)})
        cfg["runtime"]["kernel_mode"] = "legacy"
        self.assertEqual(candidates(cfg, four_bit=True), [{"id": "current", "changes": {}}])

    def test_second_stage_respects_plan_and_measured_execution(self):
        cfg = compile_branch(self.roots, self.flow, self.flow["target"], tuning=True).cfg
        r = cfg["runtime"]
        current = {"id": "current", "changes": {}, "activation_mib": 1400, "prefetch": True, "gates": 5,
                   "it_per_sec": 1., "peak_reserved_mib": 6000}
        results = [current, {"changes": {"auto_offload": True}, "it_per_sec": 1.2},
                   {"changes": {"weight_prefetch": "off"}, "it_per_sec": .92, "peak_reserved_mib": 4000},
                   {"changes": {"nvfp4_backward": True}, "it_per_sec": 2.},
                   {"changes": {"attention_backend": "efficient"}, "inactive": "unavailable", "it_per_sec": 2.}]
        self.assertFalse(refinement(cfg, results, 5))
        r.update(device="cuda", compute_mode="fast_int8", auto_offload=False, activation_offload=False)
        cfg["training"]["precision"] = "bf16"
        choices = refinement(cfg, results, 5)
        self.assertEqual(choices, [{"id": "midpoint", "changes": {"activation_cache_mib": 640}},
                                   {"id": "gates", "changes": {"ffn_gate_cache": False}},
                                   {"id": "combined", "changes": {"auto_offload": True, "weight_prefetch": "off"}}])
        self.assertTrue(dispatch_issue(choices[0], current, current))
        self.assertEqual(refinement(cfg, results, 8), choices[:2])
        current.update(prefetch=False)
        extra = refinement(cfg, results, 5)
        self.assertEqual(len(extra), 3)
        self.assertEqual(extra[-1]["changes"], {"weight_prefetch": "overlap"})
        self.assertTrue(dispatch_issue(extra[-1], current, current))
        r.update(activation_cache_mib=256)
        self.assertNotIn("midpoint", [c["id"] for c in refinement(cfg, results, 5)])
        r.update(low_vram=True)
        self.assertFalse(refinement(cfg, results, 5))

    def test_budget_and_noise(self):
        baseline = {"id": "current", "it_per_sec": 1., "peak_reserved_mib": 1000}
        other = {"id": "alt", "it_per_sec": 1.02, "peak_reserved_mib": 2000}
        self.assertEqual(recommend([baseline, other], 3), "current")
        other["it_per_sec"] = 1.5
        self.assertEqual(recommend([baseline, other], 3), "alt")
        self.assertEqual(recommend([baseline, other], 1), "current")
        self.assertIsNone(recommend([baseline, other], .5))
        self.assertIsNone(recommend([{"error": "oom"}], 0))
        other["median_it_per_sec"] = 1.01
        self.assertEqual(recommend([baseline, other], 3), "current")
        other.update(median_it_per_sec=1.5, inactive="not used")
        self.assertEqual(recommend([baseline, other], 3), "current")
        self.assertIsNone(recommend([{"id": "current", "it_per_sec": 1}], 3))

    def test_kernel_choice_requires_execution(self):
        for changes, stats, current in [
            ({"attention_backend": "flash"}, {"attention": {"flash": 1}}, {}),
            ({"nvfp4_backward": True}, {"nvfp4_calls": 1}, {}),
            ({"weight_prefetch": "off"}, {}, {"prefetch": True}),
        ]:
            choice = {"changes": changes}
            self.assertIsNone(dispatch_issue(choice, stats, current))
            self.assertTrue(dispatch_issue(choice, {"attention": {"math": 1}}, {"prefetch": False}))

    def test_fixed_bucket_no_holdouts_and_dynamic_batch(self):
        cfg = compile_branch(self.roots, self.flow, self.flow["target"], tuning=True).cfg
        cfg["training"].update(batch_size=4, max_batch_tokens=500, dynamic_batch_size=True,
                               gradient_accumulation_steps=30)
        sample = {"bucket": [128, 128], "budget_text": 10, "image_tokens": 90, "repeats": 12, "prompt": "a"}
        rows = [sample, {**sample, "bucket": [2048, 2048], "validation": True, "image_tokens": 460},
                {**sample, "bucket": [256, 256], "image_tokens": 210}]
        samples, work = workload(SimpleNamespace(samples=rows, plan=SimpleNamespace(batches=15)), cfg)
        self.assertEqual(work["bucket"], [256, 256])
        self.assertEqual((work["batch"], work["accumulation"]), (2, 8))
        self.assertEqual(len(samples), 2)
        self.assertEqual(probe_config(cfg, work)["runtime"]["cache_dir"], "")
        self.assertEqual(cfg["training"]["batch_size"], 4)

        from lp_trainer.speed_probe import summarize
        from lp_trainer.tuning import probe_batches

        rows[0]["repeats"] = 36
        checked = SimpleNamespace(samples=rows, plan=SimpleNamespace(batches=15))
        samples, work = workload(checked, cfg, multi_bucket=True)
        self.assertEqual([s["batch"] for s in work["segments"]], [2, 4])
        self.assertEqual([s["batches"] for s in work["segments"]], [6, 9])
        self.assertEqual(len(samples), 6)
        batches = list(probe_batches(work))
        self.assertEqual(batches, [[0, 1]] * 56 + [[2, 3, 4, 5]] * 56)
        cfg["training"]["extra_steps"] = 23
        self.assertEqual(probe_config(cfg, work)["training"]["extra_steps"], 0)
        stats = summarize(work, [[.5] * MEASURE, [.25] * MEASURE])
        self.assertAlmostEqual(stats["it_per_sec"], 1 / .35)
        self.assertAlmostEqual(stats["images_per_sec"], 8 * 3.2 / .35)

    def test_multibucket_probe_uses_real_samples(self):
        nodes = {n["id"]: n["params"] for n in self.body["flow"]["nodes"]}
        nodes["dataset"].update({"data.buckets": True, "data.resolution": 128})
        job = self.tuner.start({**self.body, "multi_bucket": True})
        result = self.wait(job)
        self.assertEqual(result["phase"], "complete", result)
        work = result["work"]
        self.assertGreater(len(work["segments"]), 1, result)
        self.assertEqual(work["covered_batches"], work["total_batches"])
        for row in result["results"]:
            self.assertNotIn("error", row)
            self.assertEqual(len(row["segments"]), len(work["segments"]))
            for r, s in zip(row["segments"], work["segments"], strict=True):
                self.assertEqual(r["bucket"], s["bucket"])
                self.assertGreaterEqual(r["max_ms"], r["min_ms"])
                self.assertGreater(r["images_per_sec"], 0)
        self.assertFalse(self.wait(self.tuner.start(self.body))["cached"])

    def test_real_cpu_probe_cached_validation_and_cancel(self):
        job = self.tuner.start(self.body)
        with self.assertRaises(Problem):
            self.tuner.start(self.body)
        result = self.wait(job)
        self.assertEqual(result["phase"], "complete", result)
        self.assertFalse(result["cached"])
        self.assertEqual(result["machine"]["device"], "cpu")
        for row in result["results"]:
            self.assertNotIn("error", row)
            self.assertGreater(row["it_per_sec"], 0.)
            self.assertGreater(row["median_it_per_sec"], 0.)
            self.assertAlmostEqual(row["images_per_sec"], row["it_per_sec"] * 2)
        compiled = compile_branch(self.roots, self.flow, self.flow["target"], tuning=True)
        # A timing must not survive changes under identical paths.
        from lp_service.inspection import actual_hashes, input_identity
        from lp_trainer.identity import measured_inputs
        from lp_trainer.validation import preflight

        plan = preflight(compiled.cfg, verify_files=True, acquire=False, token_report=True)
        identity = {"data": input_identity(plan.samples, plan.manifest["tag_csv"]),
                    "hashes": actual_hashes(plan.parts), "adapter_sources": plan.adapter_sources,
                    "resume": plan.resume_source}
        self.assertEqual(measured_inputs(**identity), result["inputs"])
        self.assertIsNotNone(self.tuner.measurement(compiled.cfg, identity))
        for key in identity:
            self.assertIsNone(self.tuner.measurement(compiled.cfg, {**identity, key: "changed"}))
        second = self.wait(self.tuner.start(self.body))
        self.assertTrue(second["cached"], second)
        altered = copy.deepcopy(self.body)
        altered["candidate"] = "prefetch"
        nodes = {n["id"]: n["params"] for n in altered["flow"]["nodes"]}
        nodes["runtime"]["runtime.prefetch_batches"] = 2
        self.assertTrue(self.tuner.validate(second["id"], altered)["valid"])
        nodes["train"]["training.max_steps"] = 17
        with self.assertRaises(Problem):
            self.tuner.validate(second["id"], altered)
        caption = self.base / "data" / "0.txt"
        original = caption.read_bytes()
        try:
            caption.write_text("a new caption", encoding="utf8")
            third = self.wait(self.tuner.start(self.body))
            self.assertEqual(third["phase"], "complete", third)
            self.assertFalse(third["cached"])
        finally:
            caption.write_bytes(original)
        with self.assertRaises(Problem) as stale:
            self.tuner.get(second["id"])
        self.assertEqual(stale.exception.status, 410)
        job = self.tuner.start({**self.body, "refresh": True})
        self.tuner.get(job["id"], stop=True)
        self.assertEqual(self.wait(job)["phase"], "canceled")
        self.assertEqual(self.store.page()["total"], 0)
        self.assertEqual(list((self.store.home / "output").iterdir()), [])
        self.assertFalse((self.store.home / "cache" / "encoding").exists())
        self.assertEqual(list(self.store.home.glob("speed-*")), [])
        self.assertFalse(self.store.operation)

    def test_expired_heartbeat_and_service_close_release_worker(self):
        with patch("lp_service.tuning._LEASE", 0):
            job = self.tuner.start(self.body)
            self.assertEqual(self.wait(job)["phase"], "canceled")
        self.assertFalse(self.store.operation)
        job = self.tuner.start(self.body)
        self.tuner.close()
        self.assertEqual(self.tuner.get(job["id"])["phase"], "canceled")
        self.assertFalse(self.tuner.thread.is_alive())
        self.assertFalse(self.store.operation)
        self.assertFalse(list(self.store.home.glob("speed-*")))
        with self.assertRaises(Problem):
            self.tuner.start(self.body)

    def test_missing_files_do_not_trigger_acquisition(self):
        other = self.base / "empty"
        other.mkdir()
        nodes = {n["id"]: n["params"] for n in self.body["flow"]["nodes"]}
        nodes["model"].update({"model.root": self.roots.add("models", other), "model.offline": False})
        result = self.wait(self.tuner.start(self.body))
        self.assertEqual(result["phase"], "failed")
        self.assertIn("不会下载", result["error"])
        self.assertEqual(list(other.iterdir()), [])
        self.assertFalse((self.store.home / "cache" / "models").exists())

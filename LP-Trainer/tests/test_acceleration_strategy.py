"""Preflight policy, exact historical evidence and repeatable submissions, without CUDA."""

import copy
import itertools
import json
import tempfile
import time
import tomllib
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

try:
    import tomli_w  # noqa: F401
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None

from lp_service import acceleration_history
from lp_service.acceleration import freeze, plan
from lp_service.agent.routing import active_node
from lp_service.checks import Checks
from lp_service.compiler import compile_branch
from lp_service.errors import Problem
from lp_service.graph import Graph
from lp_service.inspection import inspect_branch
from lp_service.modules import ACCELERATION
from lp_service.native import import_native
from lp_service.resources import Roots
from lp_service.store import Store
from lp_service.submission import allocate, recompile, submit, verify_config
from lp_trainer import __version__
from lp_trainer.identity import measured_inputs
from lp_trainer.tuning import dispatch_issue, refinement
from tests.fixtures import tiny_pipeline

CARD = dict(device="cuda", name="test GPU", capability=[12, 0], total_mib=16303, free_mib=14400,
            driver=13050, torch="2.13.test")


def row(key, changes, rate, peak=5000):
    return dict(id=key, changes=changes, it_per_sec=rate, median_it_per_sec=rate, peak_reserved_mib=peak)


class Acceleration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = p = Path(temp.name).resolve()
        cls.native = tiny_pipeline(p).read_text(encoding="utf8")
        (p / "runs").mkdir()

    def setUp(self):
        p = self.root
        self.home = p / uuid.uuid4().hex
        self.roots = Roots(self.home, [("output", p / "runs"), ("models", p / "model"),
                                      ("data", p / "data"), ("imports", p)])
        self.flow = import_native(self.roots, self.native, self.roots.reference(p, ["imports"]))
        self.nodes = {n["kind"]: n for n in self.flow["nodes"]}
        self.host = self.nodes["runtime"]
        self.params = self.host["params"]
        self.params.update({"runtime.device": "cuda", "training.precision": "bf16"})
        self.host["acceleration"] = "auto"
        mocked = patch("lp_service.devices.accelerator", return_value=dict(CARD))
        self.card = mocked.start()
        self.addCleanup(mocked.stop)

    def compile(self):
        return compile_branch(self.roots, self.flow, "train")

    def inspect(self):
        return inspect_branch(self.roots, self.compile())

    def add(self, kind, host="runtime", **params):
        node = dict(id=kind, kind=kind, version=1, params=params)
        self.flow["nodes"].append(node)
        self.flow["edges"].append(dict(source=kind, out=kind, target=host, port=kind))
        return node

    def save(self, *rows, inputs=None, **extra):
        comp = self.compile()
        _, identity = inspect_branch(self.roots, comp)
        signature = measured_inputs(*(identity.get(k) for k in ("data", "hashes", "adapter_sources", "resume")))
        result = dict(machine={**CARD, "engine": __version__}, measured_at=int(time.time()), inputs=inputs or signature,
                      work=dict(measured=5, accumulation=2, requested_accumulation=2, multi_bucket=True),
                      results=[row("current", {}, 1), *rows])
        acceleration_history.remember(self.home, self.compile().cfg, {**result, **extra})

    def test_preflight_batch_advice_keeps_workflow_and_submission_unchanged(self):
        from lp_service import batch_history
        from lp_trainer.batch_search import search
        from lp_trainer.validation import preflight

        subset = next(n for n in self.flow["nodes"] if "data.directory" in n["params"])
        subset["params"]["data.repeats"] = 4
        cfg = self.compile().cfg
        checked = preflight(cfg, verify_files=True, token_report=True)
        _, work, options = search(checked, cfg, 2, "balanced", True)
        before, identity = self.inspect()
        signature = measured_inputs(*(identity.get(k) for k in ("data", "hashes", "adapter_sources", "resume")))
        result = dict(work=work, measured_at=int(time.time()), machine=dict(CARD, engine=__version__),
                      inputs=signature, results=[dict(op, it_per_sec=1 + i/4, median_it_per_sec=1 + i/4,
                                                      peak_reserved_mib=5100 + i*64) for i, op in enumerate(options)])
        batch_history.remember(self.home, cfg, result)
        after, final_identity = self.inspect()
        self.assertEqual(final_identity, identity)
        self.assertEqual(before["effective"], after["effective"])
        self.assertEqual(after["batch_offer"]["suggested"]["batch"], 2)
        self.assertEqual(after["batch_offer"]["current"]["accumulation"], 2)
        self.assertEqual(after["batch_offer"]["measurements"], 1)
        self.assertEqual(after["acceleration"]["source"], "rules")
        self.assertFalse((self.home / "operator-measurements.json").exists())
        self.nodes["train"]["params"]["training.seed"] = 142
        self.assertNotIn("batch_offer", self.inspect()[0])

    def test_preflight_fit_reprices_actual_buckets_and_never_submits(self):
        from lp_trainer.components.moss_image.memory import estimate

        # Keep the fixture files tiny but price a full transformer. The
        # actual planner still computes accumulation, placement and offload.
        def price(cfg, part, samples, *a, **kw):
            sized = dict(part, config=dict(part["config"], dim=3072, ffn_dim=8192, num_layers=42))
            return estimate(cfg, sized, [dict(s, bucket=(640, 640)) for s in samples], *a, **kw)

        subset = next(n for n in self.flow["nodes"] if "data.directory" in n["params"])
        subset["params"]["data.repeats"] = 8
        train = self.nodes["train"]["params"]
        train.update({"training.batch_size": 4, "training.gradient_accumulation_steps": 1})
        self.params.update({"runtime.train_reserve_gib": 1., "training.gradient_checkpointing": False})
        original = copy.deepcopy(self.flow)
        with patch("lp_trainer.components.moss_image.memory.estimate", price):
            info, original_id = self.inspect()
            fit = info["batch_offer"]
            self.assertEqual(fit["goal"], "fit")
            self.assertGreater(fit["current"]["planned_bytes"], CARD["total_mib"] * 2**20)
            self.assertEqual(fit["suggested"]["batch"], 1)
            self.assertEqual(fit["suggested"]["accumulation"], 4)
            self.assertNotIn("it_per_sec", fit["suggested"])
            self.assertEqual(self.flow, original)
            self.card.return_value = dict(CARD, total_mib=48000)
            busy, busy_id = self.inspect()
            self.assertEqual(busy_id, original_id)
            self.assertGreater(busy["estimates"]["schedule"]["shortfall_bytes"], 0)
            self.assertNotIn("batch_offer", busy)
            self.card.return_value = dict(CARD, total_mib=24576, free_mib=22400)
            self.assertEqual(self.inspect()[0]["batch_offer"]["suggested"]["batch"], 2)
            self.card.return_value = dict(CARD, free_mib=3584)
            self.assertNotIn("batch_offer", self.inspect()[0])
            self.card.return_value = dict(CARD)
            subset["params"]["data.repeats"] = 7
            self.assertNotIn("batch_offer", self.inspect()[0])
            subset["params"]["data.repeats"] = 8
            train.update({"training.batch_size": 1, "training.gradient_accumulation_steps": 4})
            after = self.inspect()[0]
            self.assertEqual(fit["suggested"]["planned_bytes"], after["estimates"]["schedule"]["planned_bytes"])
            self.assertNotIn("batch_offer", after)

    def test_old_sentinel_cpu_missing_device_and_full_resume(self):
        self.host.pop("acceleration")
        self.assertIsNone(self.compile().acceleration)
        self.assertEqual(self.compile().cfg["runtime"]["compute_mode"], "deterministic")
        self.host["acceleration"] = "custom"
        self.assertIsNone(self.compile().acceleration)
        self.host["acceleration"] = "auto"
        self.params["runtime.device"] = "cpu"
        self.assertEqual(self.compile().acceleration["changes"], {})
        self.card.assert_not_called()
        self.card.return_value = None
        self.params["runtime.device"] = "cuda"
        comp = self.compile()
        self.assertEqual(comp.acceleration["changes"], {})
        self.card.reset_mock()
        self.assertEqual(plan(comp.branch, {"resume.state": "fixture-checkpoint"})["changes"], {})
        self.card.assert_not_called()
        self.host["acceleration"] = "unspecified"
        with self.assertRaisesRegex(Problem, "加速策略"):
            self.compile()

    def test_checkpoint_automatic_freeze_and_legacy_booleans(self):
        self.host["acceleration"] = "speed"
        original = copy.deepcopy(self.flow)
        comp = self.compile()
        self.assertTrue(comp.cfg["runtime"]["auto_checkpoint"])
        self.assertEqual(comp.cfg["runtime"]["adaptive_cache_policy"], "speed")
        self.assertNotIn("training.gradient_checkpointing", self.params)
        saved = freeze(self.flow, comp.acceleration)
        self.assertEqual(self.flow, original)
        self.assertEqual(compile_branch(self.roots, saved, "train").native, comp.native)
        self.params["runtime.adaptive_cache_policy"] = "memory"
        self.assertEqual(self.compile().cfg["runtime"]["adaptive_cache_policy"], "memory")
        for flag in (False, True):
            self.params["training.gradient_checkpointing"] = flag
            for strategy in ("speed", "auto", "memory", "compatible", "precision"):
                self.host["acceleration"] = strategy
                checked = self.compile()
                self.assertIs(checked.cfg["training"]["gradient_checkpointing"], flag)
                self.assertFalse(checked.cfg["runtime"]["auto_checkpoint"])
                self.assertNotIn("auto_checkpoint", checked.acceleration["changes"])
                if not flag:
                    self.assertFalse(checked.cfg["runtime"]["activation_offload"])

    def test_all_model_adapter_strategy_combinations_round_trip(self):
        bases = ("moss_image_base", "moss_image_sft", "anima", "krea2")
        for case in itertools.product(bases, ("lora", "lokr", "loha", "boft"), ACCELERATION, (0., 6., 13.),
                                      (None, "fast_int8", "deterministic")):
            base, method, policy, budget, mode = case
            with self.subTest(case=case):
                flow = copy.deepcopy(self.flow)
                nodes = {n["kind"]: n for n in flow["nodes"]}
                nodes["model"]["params"]["components.base_model"] = base
                nodes["adapter"]["params"] = {"components.adapter": method}
                nodes["runtime"]["acceleration"] = policy
                params = nodes["runtime"]["params"]
                params["runtime.vram_budget_gib"] = budget
                if mode:
                    params["runtime.compute_mode"] = mode
                if mode == "fast_int8" and base == "anima":
                    with self.assertRaisesRegex(Problem, "INT8"):
                        compile_branch(self.roots, flow, "train")
                    params["runtime.base_storage"] = "int8"
                comp = compile_branch(self.roots, flow, "train")
                saved = compile_branch(self.roots, freeze(flow, comp.acceleration), "train")
                self.assertEqual((comp.key, comp.cfg, comp.native), (saved.key, saved.cfg, saved.native))
                self.assertEqual(comp.cfg["training"]["optimizer"], "muon" if base.startswith("moss_") else "adamw")
                runtime = comp.cfg["runtime"]
                if mode:
                    self.assertEqual(runtime["compute_mode"], mode)
                self.assertFalse(runtime.get("nvfp4_backward"))
                if method != "lora" or not base.startswith("moss_"):
                    self.assertLessEqual(runtime.get("ffn_chunk_rows", -1), 0)

    def test_device_budget_model_and_precision_guards(self):
        original = copy.deepcopy(self.flow)
        comp = self.compile()
        self.assertEqual(comp.cfg["runtime"]["compute_mode"], "fast_bf16")
        self.assertTrue(comp.cfg["runtime"]["adaptive_cache"])
        self.assertEqual(original, self.flow)
        self.card.return_value = {**CARD, "capability": [7, 5]}
        self.assertEqual(self.compile().cfg["runtime"]["compute_mode"], "deterministic")
        self.card.return_value = dict(CARD)
        self.params.update({"runtime.vram_budget_gib": 6., "runtime.compute_mode": "fast_int8",
                            "runtime.base_storage": "int8"})
        comp = self.compile()
        self.assertEqual(comp.acceleration["budget_mib"], 6144)
        self.assertEqual(comp.cfg["runtime"]["ffn_chunk_rows"], 4096)
        self.assertEqual(comp.cfg["runtime"]["weight_prefetch"], "off")
        self.assertEqual(comp.cfg["runtime"]["activation_cache_mib"], 0)
        self.assertFalse(comp.cfg["runtime"]["nvfp4_backward"])
        self.assertEqual(comp.cfg["runtime"]["lora_down"], "legacy")
        self.assertEqual(comp.cfg["runtime"]["kernel_mode"], "auto")
        self.assertEqual(comp.cfg["lora"]["rank"], 4)
        self.assertEqual(comp.cfg["lora"]["alpha"], 4)
        for base in ("anima", "krea2", "moss_image_sft"):
            self.nodes["model"]["params"]["components.base_model"] = base
            compiled = self.compile()
            self.assertEqual(compiled.cfg["runtime"]["ffn_chunk_rows"], 4096 if base.startswith("moss") else -1)
            self.assertEqual(comp.cfg["training"]["batch_size"], compiled.cfg["training"]["batch_size"])
        self.params["runtime.vram_budget_gib"] = 14.
        self.host["acceleration"] = "speed"
        self.assertEqual(self.compile().cfg["runtime"]["weight_prefetch"], "overlap")
        self.host["acceleration"] = "compatible"
        self.assertEqual(self.compile().cfg["runtime"]["kernel_mode"], "legacy")
        self.params["runtime.compute_mode"] = "deterministic"
        self.host["acceleration"] = "auto"
        self.assertEqual(self.compile().cfg["runtime"]["compute_mode"], "deterministic")

    def test_parallel_inputs_take_precedence_and_reject_duplicate_wires(self):
        self.host["acceleration"] = "memory"
        self.add("precision", **self.params, **{"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8"})
        self.params.clear()
        self.add("kernels", "precision", **{"runtime.attention_backend": "flash"})
        self.add("attention_kernel", **{"runtime.attention_backend": "efficient"})
        self.add("int8_kernel", **{"runtime.int8_gemm": "legacy"})
        self.add("lora_kernel", **{"runtime.lora_backward": "legacy"})
        self.add("norm_kernel", **{"runtime.norm_rope": "legacy"})
        self.add("ffn_kernel")
        self.add("transfer")
        for _ in range(2):
            comp = self.compile()
            self.assertEqual(comp.cfg["runtime"]["attention_backend"], "efficient")
            self.assertEqual(comp.sources["runtime.attention_backend"], "attention_kernel")
            self.assertEqual(comp.cfg["runtime"]["weight_prefetch"], "auto")
            self.assertEqual(comp.cfg["runtime"]["ffn_chunk_rows"], -1)
            self.assertEqual(comp.cfg["runtime"]["int8_gemm"], "legacy")
            self.assertEqual(comp.cfg["runtime"]["norm_rope"], "legacy")
            self.assertEqual(comp.sources["runtime.norm_rope"], "norm_kernel")
            self.assertEqual(comp.acceleration["candidates"]["norm_rope"], "disabled")
            self.flow["edges"].reverse()
        self.params["runtime.int8_gemm"] = "fused"
        self.assertNotIn("runtime.int8_gemm", active_node(Graph(self.flow), self.host)["params"])
        self.params.pop("runtime.int8_gemm")
        self.flow["edges"].append(dict(source="attention_kernel", out="attention_kernel",
                                       target="kernels", port="attention_kernel"))
        with self.assertRaisesRegex(Problem, "仅保留一条"):
            self.compile()

    def test_splitting_precision_preserves_implicit_bf16_and_explicit_operator_requests(self):
        precision = self.add("precision", **self.params)
        self.params.clear()
        self.add("attention_kernel", **{"runtime.attention_backend": "efficient"})
        comp = self.compile()
        self.assertEqual(comp.cfg["runtime"]["compute_mode"], "fast_bf16")
        self.assertEqual(comp.sources["runtime.compute_mode"], "precision")
        saved = freeze(self.flow, comp.acceleration)
        self.assertEqual(compile_branch(self.roots, saved, "train").native, comp.native)
        self.assertNotIn("runtime.compute_mode", precision["params"])
        precision["params"]["runtime.compute_mode"] = "deterministic"
        with self.assertRaises(Problem):
            self.compile()

    def test_unset_legacy_group_settings_can_be_tuned_and_frozen_in_their_own_node(self):
        self.add("precision", **self.params, **{"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8"})
        self.params.clear()
        kernels = self.add("kernels", "precision")
        self.save(row("attention", {"attention_backend": "efficient"}, 1.25))
        view, identity = self.inspect()
        decision = view["acceleration"]
        self.assertEqual(decision["source"], "history")
        self.assertEqual(view["sources"]["runtime.attention_backend"], "kernels")
        frozen = freeze(self.flow, decision)
        self.assertEqual(kernels["params"], {})
        compiled = compile_branch(self.roots, frozen, "train")
        self.assertEqual(compiled.key, identity["config"])
        self.assertEqual(compiled.native, view["native"])
        self.assertEqual(compiled.cfg, view["effective"])
        kernels["params"]["runtime.attention_backend"] = "flash"
        with self.assertRaisesRegex(Problem, "重新预检"):
            freeze(self.flow, decision)
        self.assertEqual(self.inspect()[0]["effective"]["runtime"]["attention_backend"], "flash")
        kernels["params"].clear()
        self.add("attention_kernel", "kernels")
        self.assertEqual(self.inspect()[0]["effective"]["runtime"]["attention_backend"], "auto")
        self.host["acceleration"] = "compatible"
        self.assertEqual(self.compile().cfg["runtime"]["kernel_mode"], "legacy")

    def test_exact_verified_inputs_and_robust_history(self):
        self.save(row("noise", {"weight_prefetch": "off"}, 1.02),
                  dict(row("unstable", {"weight_prefetch": "off"}, 2), median_it_per_sec=.99),
                  row("inactive", {"int8_gemm": "fused"}, 5),
                  dict(row("fallback", {"weight_prefetch": "overlap"}, 5), inactive="fallback"),
                  row("oom", {"attention_backend": "efficient"}, 4, peak=15000),
                  row("bad", {"nvfp4_backward": True}, 6), row("input", {"compute_mode": "fast_int8"}, 8),
                  row("combined", {"weight_prefetch": "off", "activation_cache_mib": 512}, 1.2))
        index = self.home / "operator-measurements.json"
        self.assertNotIn(self.root.name, index.read_text(encoding="utf8"))
        self.roots = Roots(self.home, existing=True)
        view, _ = self.inspect()
        self.assertEqual(view["acceleration"]["evidence"]["id"], "combined")
        self.assertEqual(view["effective"]["runtime"]["activation_cache_mib"], 512)
        self.assertEqual(tomllib.loads(view["native"])["runtime"]["weight_prefetch"], "off")
        self.assertEqual(view["sources"]["runtime.weight_prefetch"], "runtime")
        for key, value in (("driver", 12000), ("name", "another GPU"), ("capability", [8, 9]),
                           ("free_mib", 4096), ("torch", "2.12")):
            self.card.return_value = {**CARD, key: value}
            self.assertEqual(self.inspect()[0]["acceleration"]["source"], "rules")
        self.card.return_value = dict(CARD)
        self.nodes["train"]["params"]["training.batch_size"] = 2
        self.assertEqual(self.inspect()[0]["acceleration"]["source"], "rules")
        self.nodes["train"]["params"].pop("training.batch_size")
        self.add("transfer")
        view, _ = self.inspect()
        self.assertEqual(view["effective"]["runtime"]["weight_prefetch"], "auto")
        self.assertNotIn("activation_cache_mib", view["acceleration"]["changes"])
        index.write_text("{", encoding="utf8")
        self.assertEqual(self.inspect()[0]["acceleration"]["source"], "rules")

    def test_measurements_respect_optimizer_work_and_sampling_seed(self):
        params = self.add("optimizer", "train")["params"]
        params["training.optimizer"] = "muon"
        params["training.ns_steps"] = 5
        self.save(row("attention", {"attention_backend": "efficient"}, 1.25))
        self.assertEqual(self.inspect()[0]["acceleration"]["source"], "history")
        params["training.ns_steps"] = 4
        self.assertEqual(self.inspect()[0]["acceleration"]["source"], "rules")
        params["training.ns_steps"] = 5
        self.nodes["train"]["params"]["training.seed"] = 142
        self.assertEqual(self.inspect()[0]["acceleration"]["source"], "rules")

    def test_expired_incomplete_and_wrong_dataset_ignored(self):
        change = row("overlap", {"weight_prefetch": "off"}, 2)
        self.save(change, inputs="different")
        self.save(change, measured_at=int(time.time()) - 31 * 86400)
        self.save(change, work=dict(measured=3))
        self.save(change, work=dict(measured=5, accumulation=8, requested_accumulation=10))
        self.assertEqual(self.inspect()[0]["acceleration"]["source"], "rules")
        self.save(change)
        self.assertEqual(self.inspect()[0]["acceleration"]["source"], "history")
        path = self.home / "operator-measurements.json"
        raw = json.loads(path.read_bytes())
        raw["reports"][0]["results"][1]["changes"] = {"cache_dir": "bad"}
        path.write_text(json.dumps(raw), encoding="utf8")
        self.assertEqual(self.inspect()[0]["effective"]["runtime"]["weight_prefetch"], "auto")

    def test_repeat_history_needs_recent_gain_majority_and_worst_peak_with_matching_coverage(self):
        change = {"attention_backend": "efficient"}
        self.save(row("attention", change, .88, peak=6220))
        self.save(row("attention", change, 1.25, peak=5540))
        view, _ = self.inspect()
        self.assertEqual(view["acceleration"]["evidence"]["id"], "current")
        self.save(row("attention", change, 1.16, peak=5500))
        view, _ = self.inspect()
        evidence = view["acceleration"]["evidence"]
        self.assertEqual(evidence["id"], "attention")
        self.assertEqual(evidence["repeats"], 3)
        self.assertEqual(evidence["peak_reserved_mib"], 6220)
        self.save(row("attention", change, 1.01))
        self.assertEqual(self.inspect()[0]["acceleration"]["evidence"]["id"], "current")
        self.save(row("attention", change, 1.3),
                  work=dict(measured=5, accumulation=2, requested_accumulation=2, multi_bucket=False))
        evidence = self.inspect()[0]["acceleration"]["evidence"]
        self.assertEqual(evidence["id"], "attention")
        self.assertEqual(evidence["repeats"], 1)
        self.assertFalse(evidence["multi_bucket"])

    def test_slow_fit_beats_an_over_budget_baseline_and_no_unmeasured_combination(self):
        base = row("current", {}, 1, peak=6880)
        safe = row("cache", {"activation_cache_mib": 256}, .92, peak=5770)
        attn = row("attention", {"attention_backend": "efficient"}, 1.35, peak=6270)
        sweeps = [[base, safe, attn], [base, dict(attn, peak_reserved_mib=5930)]]
        self.assertIsNone(acceleration_history._winner(sweeps, 5500))
        self.assertEqual(acceleration_history._winner(sweeps, 6000)["changes"], safe["changes"])
        self.assertEqual(acceleration_history._winner(sweeps, 6500)["changes"], attn["changes"])
        self.assertEqual(acceleration_history._winner([[base, safe], [base, attn]], 8192)["id"], "current")

    def test_balanced_memory_decision_uses_a_real_patch_and_can_be_frozen(self):
        self.save(row("attention", {"attention_backend": "efficient"}, .985, peak=4352))
        view, _ = self.inspect()
        plan = view["acceleration"]
        self.assertEqual(plan["evidence"]["saving"]["saved_mib"], 648)
        self.assertEqual(plan["evidence"]["saving"]["threshold"], .98)
        self.assertEqual(view["effective"]["runtime"]["attention_backend"], "efficient")
        self.assertEqual(tomllib.loads(view["native"])["runtime"]["attention_backend"], "efficient")
        frozen = freeze(self.flow, plan)
        self.assertEqual(compile_branch(self.roots, frozen, "train").cfg, view["effective"])
        self.assertNotIn("runtime.attention_backend", self.params)
        self.add("attention_kernel", **{"runtime.attention_backend": "auto"})
        self.assertEqual(self.inspect()[0]["effective"]["runtime"]["attention_backend"], "auto")

    def test_memory_respects_its_residency_policy_and_speed_keeps_the_faster_reference(self):
        for strategy in ("memory", "speed"):
            self.host["acceleration"] = strategy
            self.save(row("attention", {"attention_backend": "efficient"}, .93, peak=4600))
            view, _ = self.inspect()
            expected = "attention" if strategy == "memory" else "current"
            self.assertEqual(view["acceleration"]["evidence"]["id"], expected)
            if strategy == "memory":
                self.assertEqual(view["effective"]["runtime"]["activation_cache_mib"], 0)
                self.assertEqual(view["effective"]["runtime"]["weight_prefetch"], "off")
                self.assertEqual(view["acceleration"]["evidence"]["saving"]["threshold"], .9)

    def test_reject_duplicate_report_ids_and_mismatched_dispatch(self):
        change = row("attention", {"attention_backend": "efficient"}, 1.5)
        self.save(dict(change, execution={"op_int8_gemm_mismatch": 1}))
        self.assertEqual(self.inspect()[0]["effective"]["runtime"]["attention_backend"], "auto")
        self.assertTrue(dispatch_issue(change, {"execution": {"op_lora_backward_mismatch": 1}}, {}))
        self.save(change)
        path = self.home / "operator-measurements.json"
        raw = json.loads(path.read_bytes())
        raw["reports"][0]["results"].insert(1, row("attention", {"weight_prefetch": "off"}, 2., peak=20000))
        path.write_text(json.dumps(raw), encoding="utf8")
        view, _ = self.inspect()
        self.assertEqual(view["effective"]["runtime"]["weight_prefetch"], "auto")
        self.assertEqual(view["effective"]["runtime"]["attention_backend"], "auto")

    def test_explicit_attention_satisfies_implicit_mode_before_engine_validation(self):
        self.add("attention_kernel", **{"runtime.attention_backend": "efficient"})
        comp = self.compile()
        self.assertEqual(comp.cfg["runtime"]["compute_mode"], "fast_bf16")
        self.assertEqual(comp.cfg["runtime"]["attention_backend"], "efficient")
        self.assertIn("attention_backend", comp.acceleration["locked"])
        self.params["runtime.compute_mode"] = "deterministic"
        with self.assertRaises(Problem):
            self.compile()

    def test_submission_freezes_preflight_even_after_budget_and_measurements_change(self):
        self.save(row("attention", {"attention_backend": "efficient"}, 1.25))
        store = Store(self.home)
        checks = Checks(self.roots)
        self.addCleanup(checks.close)
        body = dict(request_id=uuid.uuid4().hex, flow=self.flow, target="train")
        cid = body["check_id"] = checks.begin(body)["id"]
        deadline = time.monotonic() + 15
        while (view := checks.get(cid)["view"])["state"] == "checking":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        self.assertEqual(view["state"], "ready", view.get("error"))
        self.assertEqual(view["acceleration"]["source"], "history")
        self.card.side_effect = AssertionError("queue may not re-probe CUDA")
        altered = copy.deepcopy(self.flow)
        next(n for n in altered["nodes"] if n["kind"] == "runtime")["acceleration"] = "speed"
        with self.assertRaisesRegex(Problem, "重新预检"):
            freeze(altered, view["acceleration"])
        (self.home / "operator-measurements.json").write_text("{}", encoding="utf8")
        key = submit(store, checks, body)
        record = store.snapshot(key)
        self.assertEqual(record["config"], view["effective"])
        self.assertEqual(record["native"], view["native"])
        self.assertEqual(record["acceleration"]["source"], "history")
        self.assertEqual(self.host["acceleration"], "auto")
        self.assertEqual(next(n for n in record["flow"]["nodes"] if n["kind"] == "runtime")["acceleration"], "custom")
        self.assertEqual(recompile(self.home, record)[1].cfg, view["effective"])
        location = allocate(store, key, record)
        _, path = verify_config(store, key, record, location)
        self.assertEqual(tomllib.loads(path.read_text(encoding="utf8"))["runtime"]["attention_backend"], "efficient")

    def test_verified_headers_and_per_method_controls(self):
        self.params.update({"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8"})
        self.nodes["adapter"]["params"] = {"components.adapter": "lokr", "lokr.rank": 0, "lokr.factor": 8}
        self.add("lora_kernel", **{"runtime.lokr_mix": "legacy"})
        self.add("int8_kernel", **{"runtime.int8_decode": "legacy"})
        self.assertEqual(self.compile().acceleration["candidates"]["convrot"], "candidate")
        view, _ = self.inspect()
        plan = view["acceleration"]
        self.assertEqual(plan["candidates"]["convrot"], "unrotated")
        self.assertNotIn("ConvRot 旋转融合", plan["operators"])
        self.assertEqual(plan["candidates"]["lora_forward"], "adapter")
        self.assertEqual(plan["candidates"]["lokr_projection"], "candidate")
        self.assertEqual(plan["candidates"]["lokr_mix"], "disabled")
        self.assertEqual(view["sources"]["runtime.lokr_mix"], "lora_kernel")
        self.assertEqual(view["sources"]["runtime.int8_decode"], "int8_kernel")
        self.assertIn("lokr_projection", plan["locked"])
        self.host["acceleration"] = "custom"
        manual, _ = self.inspect()
        self.assertEqual(manual["operator_candidates"]["convrot"], "unrotated")
        self.assertEqual(manual["operator_candidates"]["lokr_mix"], "disabled")
        self.assertEqual(tomllib.loads(manual["native"])["runtime"]["lokr_mix"], "legacy")

    def test_history_requires_hit_before_disabling_an_operator_and_honors_new_wires(self):
        self.params.update({"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8"})
        base = dict(row("current", {}, 1), execution={"op_norm_rope_used": 6})
        off = row("norm_rope_native", {"norm_rope": "legacy"}, 1.25)
        self.save(results=[base, off, row("never_hit", {"int8_decode": "legacy"}, 2),
                           dict(row("still_active", {"norm_rope": "legacy"}, 3), execution=base["execution"])])
        view, _ = self.inspect()
        self.assertEqual(view["acceleration"]["evidence"]["id"], off["id"])
        self.assertEqual(view["acceleration"]["candidates"]["norm_rope"], "disabled")
        self.assertEqual(view["effective"]["runtime"]["norm_rope"], "legacy")
        self.add("norm_kernel")
        view, _ = self.inspect()
        self.assertEqual(view["effective"]["runtime"]["norm_rope"], "auto")
        self.assertEqual(view["acceleration"]["candidates"]["norm_rope"], "candidate")

    def test_moss_packed_replay_requires_real_recomputations(self):
        from lp_trainer.kernels.stats import dispatch_metrics

        self.params.update({"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8",
                            "training.gradient_checkpointing": True})
        cfg = self.compile().cfg
        cfg["training"]["batch_size"] = 2
        base = row("current", {}, 1)
        packed = dict(used=10, calls=10, backend="fa2_sm120", captured=0, replayed=0)
        flash = dict(row("flash", {"moss_flash_varlen": True}, .99),
                     execution=dispatch_metrics({"moss_flash_varlen": packed}))
        cache = dict(row("cache", {"moss_cache_policy": "cost"}, .98),
                     execution={"op_moss_cache_policy_used": 5})
        rows = [base, flash, cache]
        trial = refinement(cfg, rows, 12)[0]
        self.assertEqual(trial["id"], "moss_packed_replay")
        self.assertEqual(trial["changes"], {**flash["changes"], **cache["changes"]})
        self.assertLessEqual(len(refinement(cfg, rows, 12)), 3)
        self.assertNotIn(trial, refinement(cfg, rows, 4))
        self.assertNotIn(trial, refinement(cfg, [base, dict(flash, inactive="skipped"), cache], 12))
        self.assertNotIn(trial, refinement(cfg, [base, dict(flash, execution={}), cache], 12))
        stats = {"execution": cache["execution"] | flash["execution"]}
        self.assertTrue(dispatch_issue(trial, stats, base))
        packed.update(captured=4, replayed=4)
        stats["execution"].update(dispatch_metrics({"moss_flash_varlen": packed}))
        self.assertFalse(dispatch_issue(trial, stats, base))
        self.assertIsNone(dispatch_metrics({"moss_flash_varlen": dict(packed, replayed=7)}).get(
            "op_moss_flash_varlen_replayed"))

    def test_moss_auto_trials_require_evidence_and_keep_recipes(self):
        from lp_service.forecasts import measured_key
        from lp_trainer.tuning import candidates
        from lp_trainer.tuning_moss import applicable

        self.params.update({"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8",
                            "training.gradient_checkpointing": True})
        cfg = self.compile().cfg
        original = copy.deepcopy(cfg)
        cfg["lora"].update(blocks=list(range(10, 42)), rank=32)
        cfg["training"]["batch_size"] = 1
        choices = {r["id"]: r["changes"] for r in candidates(cfg, optimize=True)}
        for key in ("moss_gate_gradient", "moss_residual_fusion", "moss_frozen_ffn",
                    "moss_single_attention", "moss_tile_order"):
            self.assertEqual(choices[key], {key: True})
        self.assertEqual(choices["moss_cache_cost"], {"moss_cache_policy": "cost"})
        self.assertEqual(choices["moss_cache_qkv"], {"moss_cache_policy": "qkv"})
        self.assertNotIn("moss_lokr_backward", choices)
        self.assertNotIn("moss_frozen_ffn", {r["id"] for r in candidates(cfg)})
        for patch in choices.values():
            self.assertFalse(patch.keys() & {"schedule", "moss_clean_end"})
        self.assertFalse(applicable(cfg, choices["moss_gate_gradient"], None, (7, 5), [{"batch": 1}]))
        self.assertFalse(applicable(cfg, choices["moss_single_attention"], None, (12, 0), [{"batch": 2}]))
        self.assertTrue(applicable(cfg, choices["moss_cache_cost"], {"config": {"num_layers": 42}},
                                   (12, 0), [{"batch": 1}]))
        base = row("current", {}, 1)
        fused = dict(row("fused", choices["moss_gate_gradient"], 1.05), execution={"op_moss_gate_gradient_used": 6})
        tiles = dict(row("tiles", choices["moss_tile_order"], 1.06), execution={"op_moss_tile_order_used": 12})
        combined = refinement(cfg, [base, tiles, fused], 12)[0]
        self.assertEqual(combined["id"], "moss_combined")
        self.assertIsNotNone(dispatch_issue(combined, tiles, base))
        hits = {**fused["execution"], **tiles["execution"]}
        self.assertFalse(dispatch_issue(combined, dict(execution=hits), base))
        self.assertTrue(dispatch_issue(combined, dict(execution={**hits, "moss_projection_mismatch": 1}), base))
        self.save(dict(row("valid", tiles["changes"], 1.4), execution=tiles["execution"]),
                  row("unobserved", fused["changes"], 3.),
                  dict(row("wrong_type", {"moss_cache_policy": True}, 4.),
                       execution={"op_moss_cache_policy_used": 1}))
        view, _ = self.inspect()
        self.assertTrue(view["effective"]["runtime"]["moss_tile_order"])
        self.assertFalse(view["effective"]["runtime"]["moss_gate_gradient"])
        self.assertEqual(view["effective"]["training"]["moss_clean_end"], "off")
        self.assertEqual(view["effective"]["training"]["schedule"], original["training"]["schedule"])
        for key, value in (("moss_clean_end", "cycle"), ("schedule", "dual_cosine")):
            changed = copy.deepcopy(original)
            changed["training"][key] = value
            self.assertNotEqual(measured_key(changed), measured_key(original))
        self.add("int8_kernel")
        protected, _ = self.inspect()
        self.assertFalse(protected["effective"]["runtime"]["moss_tile_order"])

    def test_moss_probes_require_measured_hits_compatible_environment_and_free_inputs(self):
        from lp_service.forecasts import measured_key

        self.params.update({"runtime.compute_mode": "fast_bf16", "runtime.activation_offload": True,
                            "training.gradient_checkpointing": True})
        self.nodes["train"]["params"]["training.batch_size"] = 2
        base = self.compile().cfg
        self.assertFalse(base["runtime"]["moss_flash_varlen"])
        self.assertFalse(base["runtime"]["async_activation_offload"])
        with patch("lp_trainer.kernels.hardware.flash_environment", return_value=(("provider", 1, 2),)):
            self.save(row("zero", {"moss_flash_varlen": True}, 8.),
                      dict(row("too_large", {"moss_flash_varlen": True}, 4., 15000),
                           execution={"op_moss_flash_varlen_used": 8}),
                      dict(row("both", {"moss_flash_varlen": True, "async_activation_offload": True}, 1.4),
                           execution={"op_moss_flash_varlen_used": 8, "op_async_activation_offload_used": 4}),
                      dict(row("not_both", {"moss_flash_varlen": True, "async_activation_offload": True}, 2.),
                           execution={"op_moss_flash_varlen_used": 8}))
            result, _ = self.inspect()
            self.assertEqual(result["acceleration"]["evidence"]["id"], "both")
            self.assertTrue(result["effective"]["runtime"]["moss_flash_varlen"])
            self.assertTrue(result["effective"]["runtime"]["async_activation_offload"])
            self.assertTrue(tomllib.loads(result["native"])["runtime"]["async_activation_offload"])
            for k, value in (("moss_loss_by_noise", True), ("moss_clean_end", "adaptive"),
                             ("moss_residual_interval", 50)):
                other = copy.deepcopy(base)
                other["training"][k] = value
                self.assertNotEqual(measured_key(other), measured_key(base))
            with patch("lp_trainer.kernels.hardware.flash_environment", return_value=()):
                no_binary, _ = self.inspect()
                self.assertFalse(no_binary["effective"]["runtime"]["moss_flash_varlen"])
            self.add("transfer")
            protected, _ = self.inspect()
            self.assertFalse(protected["effective"]["runtime"]["async_activation_offload"])
            self.assertFalse(protected["effective"]["runtime"]["moss_flash_varlen"])

    def test_lokr_refinement_is_bounded_and_checks_effective_dispatch(self):
        self.params.update({"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8"})
        self.nodes["adapter"]["params"] = {"components.adapter": "lokr", "lokr.rank": 32, "lokr.factor": 8}
        cfg = self.compile().cfg
        base = dict(row("current", {}, 1), prefetch=True, execution={
            "op_lokr_projection_used": 8, "op_lokr_mix_used": 5, "op_norm_rope_used": 1,
            "op_int8_decode_used": 8})
        choices = refinement(cfg, [base], 0)
        self.assertEqual(len(choices), 3)
        self.assertEqual(choices[0]["changes"], {"lokr_projection": "legacy"})
        for choice in choices:
            self.assertIsNone(dispatch_issue(choice, {"execution": {}}, base))
            self.assertTrue(dispatch_issue(choice, base, base))
            self.assertTrue(dispatch_issue(choice, {}, {}))

    def test_fp8_decode_and_convrot_are_tried_only_after_an_actual_hit(self):
        for key, mode, storage in (("fp8_decode", "fast_bf16", "fp8"), ("convrot", "fast_int8", "int8")):
            with self.subTest(key=key):
                self.params.update({"runtime.compute_mode": mode, "runtime.base_storage": storage})
                cfg = self.compile().cfg
                base = dict(row("current", {}, 1), prefetch=True, execution={"op_" + key + "_used": 4})
                self.assertFalse(refinement(cfg, [dict(base, execution={})], 0))
                choice = refinement(cfg, [base], 0)[0]
                self.assertEqual(choice["changes"], {key: "legacy"})
                self.assertIsNone(dispatch_issue(choice, {"execution": {}}, base))
                self.assertTrue(dispatch_issue(choice, base, base))
                self.assertTrue(dispatch_issue(choice, {}, {}))
                self.save(results=[base, row(choice["id"], choice["changes"], 1.07)])
                view, _ = self.inspect()
                self.assertEqual(view["effective"]["runtime"][key], "legacy")
                self.assertEqual(view["effective"]["runtime"]["base_storage"], storage)

    def test_no_unmeasured_disable_for_byte_gemm_or_lora_backward(self):
        for key in ("int8_gemm", "lora_backward"):
            choice = row("test", {key: "legacy"}, 1.5)
            base = dict(row("current", {}, 1), execution={"op_" + key + "_used": 1})
            self.assertTrue(dispatch_issue(choice, {}, {}))
            self.assertTrue(dispatch_issue(choice, base, base))
            self.assertIsNone(dispatch_issue(choice, {}, base))

    def test_refine_only_real_candidates(self):
        self.params.update({"runtime.compute_mode": "fast_int8", "runtime.base_storage": "int8"})
        cfg = self.compile().cfg
        base = row("current", {}, 1)
        counters = {"op_int8_gemm_calls": 10, "op_lora_backward_used": 5}
        changes = refinement(cfg, [{**base, "execution": counters, "prefetch": True}], 0)
        self.assertEqual([c["id"] for c in changes], ["gemm_fused", "backward_native"])
        self.assertTrue(dispatch_issue(changes[0], {}, base))
        counters["op_int8_gemm_mismatch"] = 1
        self.assertEqual(len(refinement(cfg, [{**base, "execution": counters, "prefetch": True}], 0)), 1)
        counters["op_int8_gemm_used"] = 5
        self.assertEqual(refinement(cfg, [{**base, "execution": counters, "prefetch": True}], 0)[0]["id"],
                         "gemm_native")

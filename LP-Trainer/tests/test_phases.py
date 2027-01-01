"""One model, three scopes, independent rates, exact resume on either side of a transition."""

import io
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import tomli_w
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from lp_service.compiler import compile_branch
from lp_service.history import _from_weights
from lp_service.inspection import inspect_branch
from lp_service.native import import_native
from lp_service.resources import Roots
from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.checkpoint import inspect_state
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json
from lp_trainer.plan import learning_rate
from lp_trainer.recovery import recover_exports
from lp_trainer.run import prepare, reopen
from lp_trainer.stages import verify_stage
from lp_trainer.tuning import probe_config
from lp_trainer.validation import preflight
from tests.fixtures import tiny_pipeline


class Stages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name).resolve()
        raw = tomllib.loads(tiny_pipeline(cls.root).read_text("utf8"))
        raw["training"].pop("max_steps")
        raw["training"].update(optimizer="adamw", ema_window=.5, checkpoint_every=1, gradient_every=1,
                               stages=[dict(targets="attention", max_steps=2, learning_rate=.003, warmup_steps=2),
                                       dict(max_epochs=1, learning_rate=.001, stage_optimizer="inherit"),
                                       dict(max_steps=2, learning_rate=.0005, targets="ffn", blocks=[1])])
        raw["lora"]["up_lr_ratio"] = 2.
        cls.initial = raw

    def setUp(self):
        self.raw = deepcopy(self.initial)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def fit(self, raw):
        cfg = config.parse(raw, self.root)
        prepared = prepare(cfg)
        run = reopen(cfg, prepared.directory, prepared.run_id)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        verify_stage(run, "train")
        return run.directory

    def test_mixed_durations_schedule_and_probe(self):
        cfg = config.parse(self.raw, self.root)
        plan = preflight(cfg, layer_report=True).plan
        self.assertEqual(plan.total_steps, 6)
        self.assertEqual([r["projection_count"] for r in plan.stages], [8, 12, 2])
        self.assertEqual([learning_rate(cfg["training"], i, 6, stages=plan.stages) for i in range(1, 7)],
                         [.0015, .003, .001, .001, .0005, .0005])
        work = {"segments": [{}], "accumulation": 1}
        self.assertFalse(probe_config(cfg, work)["training"]["stages"])
        self.assertNotIn("stage_scope", work)
        self.assertEqual(len(cfg["training"]["stages"]), 3)

    def test_native_chain_round_trip_and_derived_branch(self):
        p = self.root
        (p / "runs").mkdir(exist_ok=True)
        roots = Roots(p / "service", [("output", p / "runs"), ("models", p / "model"),
                                       ("data", p / "data"), ("imports", p)])
        ref = roots.reference(p, ["imports"])
        flow = import_native(roots, tomli_w.dumps(self.raw), ref)
        task = next(n for n in flow["nodes"] if n["id"] == "train")
        task["params"]["training.max_epochs"] = 123
        comp = compile_branch(roots, flow, "train")
        plan = inspect_branch(roots, comp)[0]["plan"]
        self.assertEqual([s["end"] for s in plan["stages"]], [2, 4, 6])
        self.assertEqual(comp.sources["training.stages.1.learning_rate"], "phase2")
        second = import_native(roots, comp.native, ref)
        self.assertEqual(compile_branch(roots, second, "train").cfg, comp.cfg)

        def parent(key):
            return next(e["source"] for e in flow["edges"] if e["target"] == key and e["port"] == "adapted")

        def params(key):
            return next(n["params"] for n in flow["nodes"] if n["id"] == key)

        params(parent("phase1"))["lora.down_init"] = "svd"
        flow["nodes"].append(dict(task, id="copy"))
        flow["edges"].append(dict(next(e for e in flow["edges"] if e["target"] == "train"
                                       and e["port"] == "adapted"), target="copy"))
        _from_weights(flow, "copy")
        self.assertEqual(parent("train"), "phase3")
        self.assertNotEqual(parent("copy"), "phase3")
        self.assertNotIn("lora.down_init", params(parent(parent(parent(parent("copy"))))))
        self.assertEqual(params(parent("phase1"))["lora.down_init"], "svd")

    def test_invalid_stages_before_loading(self):
        for entry in [dict(max_epochs=0), dict(max_steps=True), dict(blocks=[0, 0]),
                      dict(max_epochs=2, max_steps=1), dict(optimizer="muon"), dict(warmup_steps=5),
                      dict(blocks=[2]), dict(targets="custom"), dict(projections=["q"]), dict(stage_optimizer="no")]:
            with self.subTest(entry=entry), self.assertRaisesRegex(UserError, "第 1 段"):
                self.raw["training"]["stages"][0] = dict(max_steps=2) | entry
                preflight(config.parse(self.raw, self.root))
        for args in [dict(max_steps=1), dict(max_epochs=1), dict(stages=[{}] * 33), dict(optimizer="prodigy")]:
            with self.subTest(args=args), self.assertRaises(UserError):
                preflight(config.parse({**self.initial, "training": self.initial["training"] | args}, self.root))

    def test_masks_and_checkpoint_consistency(self):
        self.raw["lora"]["targets"] = "qv"
        with self.assertRaisesRegex(UserError, "第 3 段"):
            preflight(config.parse(self.raw, self.root))
        root = self.fit(self.initial)
        checkpoint = root / "checkpoints"
        path = checkpoint / "step_00000003"
        state = inspect_state(path)
        self.assertEqual(set(state["stage_updates"].values()), {1, 3})
        self.assertTrue(all(v == (1 if "ffn" in k else 3) for k, v in state["stage_updates"].items()))
        state["stage_updates"][state["params"][0]] += 1
        cfg = config.parse(self.initial | {"resume": {"state": str(path)}}, self.root)
        with patch("lp_trainer.validation.inspect_state", return_value=state), self.assertRaisesRegex(UserError, "阶段"):
            preflight(cfg)
        self.assertEqual(set(inspect_state(checkpoint / "step_00000005")["stage_updates"].values()), {1})
        start = load_file(checkpoint / "step_00000004/trainable.safetensors")
        end = load_file(checkpoint / "step_00000006/trainable.safetensors")
        changed = {k for k in end if not torch.equal(start[k], end[k])}
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith("layers.1.proj.ffn") for k in changed))

    def assert_match(self, a, b):
        for file in a.rglob("*.safetensors"):
            left, right = load_file(file), load_file(b / file.relative_to(a))
            self.assertEqual(left.keys(), right.keys())
            for key, t in left.items():
                self.assertTrue(torch.equal(t, right[key]), (file.name, key))

    def test_exact_resume_through_boundaries_and_extend(self):
        for mode in ("adamw", "muon", "lokr", "loha", "boft"):
            with self.subTest(mode=mode):
                raw = deepcopy(self.raw)
                if mode in ("lokr", "loha", "boft"):
                    raw["components"] = dict(adapter=mode)
                    del raw["lora"]
                    raw[mode] = dict(block_size=4, stages=2) if mode == "boft" else dict(rank=2, alpha=4.)
                else:
                    raw["training"]["optimizer"] = mode
                raw["training"]["stages"][-1]["schedule"] = "cosine"
                source = self.fit(raw) / "checkpoints"
                for saved in [2, 3, 4, 5] if mode == "adamw" else [2, 3]:
                    resume = dict(state=str(source / f"step_{saved:08d}"))
                    restored = self.fit(raw | dict(resume=resume))
                    self.assert_match(source / "step_00000006", restored / "checkpoints/step_00000006")
                raw["training"]["extra_steps"] = 1
                continued = self.fit(raw | dict(resume=dict(state=str(source / "step_00000006"))))
                self.assertEqual(read_json(continued / "result.json")["step"], 7)

    def test_dora_export_format_is_independent_of_staged_resume(self):
        raw = self.raw
        raw["lora"].update(dora=True, dora_lr_ratio=.25, block_lr=[dict(start=1, end=1, ratio=.5)])
        raw["output"].update(export_ema=True, precision="fp32")
        first = self.fit(raw)
        raw["output"]["dora_format"] = "standard"
        raw["resume"] = dict(state=str(first / "checkpoints/step_00000002"))
        second = self.fit(raw)
        final = "checkpoints/step_00000006"
        self.assert_match(second / final, first / final)
        for out, expected in [(first, "comfy_base"), (second, "direction")]:
            aux = out / final / "dora_export.safetensors"
            self.assertEqual(aux.exists(), out == first)
            dest = self.root / ("recovered-" + expected)
            recover_exports(out / final, dest)
            files = list((dest / "exports").glob("*.safetensors"))
            self.assertEqual(len(files), 2)
            self.assert_match(dest / "exports", out / "exports")
            for path in files:
                with safe_open(path, framework="pt") as f:
                    self.assertEqual(f.metadata()["lp_dora"], expected)
                    self.assertTrue(any(k.endswith(".dora_scale") for k in f.keys()))
        aux = first / final / "dora_export.safetensors"
        aux.write_bytes(aux.read_bytes()[:-1])
        with self.assertRaises(UserError):
            recover_exports(first / final, self.root / "invalid-dora")

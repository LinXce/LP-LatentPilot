"""Read-only task diagnostics and model-independent emergency exports."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.cli import main
from lp_trainer.core import train
from lp_trainer.doctor import diagnose
from lp_trainer.files import UserError, read_json, sha256, write_json
from lp_trainer.recovery import recover_exports
from lp_trainer.report import summarize_run
from lp_trainer.run import prepare
from tests.fixtures import tiny_pipeline


def snapshot(folder):
    return {p: sha256(p) for p in folder.rglob("*") if p.is_file()}


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.path = tiny_pipeline(cls.root)

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def task(self, method="lora", *, sample=False, export_ema=None):
        path = self.path
        if method == "lokr":
            cfg = self.path.read_text(encoding="utf8").replace(
                "[lora]", '[lokr]\nfactor = 2').replace(
                "schema_version = 1", 'schema_version = 1\n[components]\nadapter = "lokr"')
            path = self.root / "lokr.toml"
            path.write_text(cfg, encoding="utf8")
        cfg = config.load(path)
        cfg["training"].update(ema_window=0.5, max_steps=3)
        if export_ema is not None:
            cfg["output"]["export_ema"] = export_ema
        if sample:
            cfg["sample"].update(prompts=["blue"], negative_prompt="red",
                                 width=64, height=64, steps=2, skip_layer=-1)
        task = prepare(cfg)
        for kind in ("latents", "text"):
            with task.stage("cache-" + kind):
                self.assertEqual(encode(task, kind), 0)
        with task.stage("train"):
            self.assertEqual(train(task), 0)
        return task

    def test_doctor_works_without_optional_or_training_imports(self):
        src = Path(__file__).resolve().parents[1] / "src"
        script = ("import sys; sys.path.insert(0, sys.argv[1]); from lp_trainer.cli import main; "
                  "assert main(['doctor']) == 2; assert 'torch' not in sys.modules")
        result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", script, str(src)],
                                capture_output=True, check=True, encoding="utf8",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        report = json.loads(result.stdout.removeprefix("[LP_EVENT] "))
        self.assertFalse(report["ok"])
        self.assertIn("缺少 torch", report["errors"])
        with patch("lp_trainer.doctor._cuda", side_effect=AssertionError("GPU")):
            self.assertTrue(diagnose()["ok"])
        with patch("lp_trainer.doctor._cuda", return_value={"available": False}):
            self.assertFalse(diagnose(cuda=True)["ok"])

    def test_live_report_does_not_read_large_artifacts(self):
        task = prepare(config.load(self.path))
        self.assertEqual(summarize_run(task.directory)["status"], "prepared")
        with task.stage("cache-text"), patch("lp_trainer.report._scan", side_effect=AssertionError):
            report = summarize_run(task.directory)
            self.assertEqual(report["status"], "running")
            self.assertEqual(report["stage"], "cache-text")
            self.assertFalse(report["artifacts_checked"])

    def test_recovery_respects_normal_only_exports_but_still_checks_ema_state(self):
        for method in ("lora", "lokr"):
            with self.subTest(method):
                task = self.task(method, export_ema=False)
                report = summarize_run(task.directory)
                self.assertEqual(report["issues"], [])
                self.assertEqual(sorted((e["step"], e["ema"]) for e in report["exports"]),
                                 [(2, False), (3, False)])
                state = task.directory / "checkpoints/step_00000003"
                destination = self.root / f"normal-only-{method}"
                info = recover_exports(state, destination)
                self.assertEqual(info["exports"], [next(e["path"] for e in report["exports"] if e["final"])])
                self.assertFalse(list(destination.rglob("*-ema*.safetensors")))
                (state / "ema.safetensors").unlink()
                self.assertEqual(summarize_run(task.directory)["integrity"], "failed")

    def test_validate_and_recover_both_export_families_without_a_backbone(self):
        for method in ("lora", "lokr"):
            task = self.task(method)
            self.assertEqual(task.adapter.id, method)
            original = snapshot(task.directory)
            with (self.subTest(method), patch("lp_trainer.models.moss.load_dit", side_effect=AssertionError),
                  patch("lp_trainer.models.inputs.describe", side_effect=AssertionError)):
                report = summarize_run(task.directory)
                self.assertEqual((report["status"], report["step"]), ("completed", 3))
                self.assertEqual(report["issues"], [])
                self.assertEqual(len(report["exports"]), 4)
                for step in (2, 3):
                    state = task.directory / f"checkpoints/step_{step:08d}"
                    target = self.root / f"找回权重 {method} {step}"
                    info = recover_exports(state, target)
                    self.assertEqual(len(info["exports"]), 2)
                    self.assertEqual(info, read_json(target / "recovery.json"))
                    for path in info["exports"]:
                        actual = load_file(target / path)
                        expected = load_file(task.directory / path)
                        self.assertEqual(actual.keys(), expected.keys())
                        self.assertTrue(all(torch.equal(actual[k], expected[k]) for k in actual))
                    with self.assertRaisesRegex(UserError, "拒绝复用"):
                        recover_exports(state, target)
                self.assertEqual(original, snapshot(task.directory))

    def test_result_claims_must_match_committed_exports_and_training_start(self):
        task = self.task()
        file = task.directory / "result.json"
        result = read_json(file)
        for mutation in ({"updated": True}, {"adapter": "lokr"}, {"exports": []},
                         {"exports": [result["exports"][0]] * 2},
                         {"status": "stopped", "saved": False}):
            with self.subTest(mutation=mutation):
                write_json(file, {**result, **mutation})
                report = summarize_run(task.directory)
                self.assertEqual(report["status"], "inconsistent")
                self.assertEqual(report["integrity"], "failed")
        metrics = {k: result[k] for k in ("offloaded", "updated")}
        result.pop("exports")
        result.pop("updated")
        write_json(file, result)
        summary = summarize_run(task.directory)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual({k: summary["metrics"][k] for k in metrics}, metrics)

    def test_partial_missing_or_damaged_final_never_replaces_last_usable_checkpoint(self):
        task = self.task(sample=True)
        folder = task.directory
        healthy = summarize_run(folder)
        self.assertEqual(healthy["issues"], [])
        self.assertEqual(len(healthy["samples"]), 1)
        (folder / "checkpoints/step_00000004.partial").mkdir()
        (folder / "checkpoints/step_00000003/optimizer/adamw.safetensors").write_bytes(b"incomplete")
        next((folder / "samples").glob("*.png")).write_bytes(b"broken")
        with (folder / "events.jsonl").open("a", encoding="utf8") as f:
            f.write("{not complete")
        before = snapshot(folder)
        report = summarize_run(folder)
        self.assertEqual(report["resume_candidate"], "checkpoints/step_00000002")
        self.assertEqual([x["step"] for x in report["checkpoints"]], [2])
        self.assertEqual(report["samples"], [])
        self.assertTrue(report["issues"])
        self.assertEqual(len(report["warnings"]), 2)
        self.assertEqual(main(["report", "--run-dir", str(folder)]), 2)
        self.assertEqual(before, snapshot(folder))

    def test_export_only_requires_the_committed_checkpoint_and_its_binding(self):
        task = self.task()
        state = task.directory / "checkpoints/step_00000003"
        (task.directory / "exports/same.safetensors").unlink()
        report = summarize_run(task.directory)
        self.assertTrue(any("export" in item for item in report["issues"]))
        with self.assertRaisesRegex(UserError, "历史任务"):
            recover_exports(state, task.directory / "repair")
        target = self.root / "recovered"
        with patch("lp_trainer.methods.weights.write_export", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                recover_exports(state, target)
        self.assertFalse(target.exists())
        self.assertEqual(main(["export", "--state", str(state), "--output", str(target)]), 0)
        self.assertTrue((target / "exports/same.safetensors").is_file())
        info = read_json(task.directory / "resolved.json")
        info["config"]["lora"]["alpha"] *= 2
        write_json(task.directory / "resolved.json", info)
        with self.assertRaisesRegex(UserError, "训练设置"):
            recover_exports(state, self.root / "untrusted")

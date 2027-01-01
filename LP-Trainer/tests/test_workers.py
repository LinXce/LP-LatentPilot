"""The installed coordinator owns import resolution and verifies actual stage outputs."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.cli import main, sequence
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json, write_json
from lp_trainer.report import summarize_run
from lp_trainer.run import prepare
from lp_trainer.stages import acknowledge_stage, verify_stage
from tests.fixtures import tiny_pipeline


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.path = tiny_pipeline(cls.root)

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_foreign_checkout_in_working_directory_does_not_replace_workers(self):
        unrelated = self.root / "另一个 副本/lp_trainer"
        unrelated.mkdir(parents=True)
        (unrelated / "__init__.py").write_text("", encoding="utf8")
        (unrelated / "__main__.py").write_text('print("UNRELATED_ENGINE")', encoding="utf8")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        import lp_trainer

        base = Path(lp_trainer.__file__).resolve().parents[1]
        script = ("import sys; sys.path.insert(0,sys.argv[1]); from lp_trainer.cli import main; "
                  "raise SystemExit(main(['run', '--config', sys.argv[2]]))")
        result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(base), str(self.path)],
                                cwd=unrelated.parent, env=env, capture_output=True, timeout=240,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), encoding="utf8")
        self.assertEqual(result.returncode, 0, result.stdout[-1200:] + result.stderr[-500:])
        self.assertNotIn("UNRELATED_ENGINE", result.stdout)
        events = [json.loads(x.removeprefix("[LP_EVENT] ")) for x in result.stdout.splitlines()
                  if x.startswith("[LP_EVENT] ")]
        folder = Path(next(e["directory"] for e in events if e["event"] == "prepared"))
        self.assertEqual(summarize_run(folder)["status"], "completed")
        self.assertTrue((folder / "exports/same.safetensors").is_file())

    def test_stage_preflight_errors_are_journaled_only_once_and_only_by_owner(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        config_path = tiny_pipeline(root)
        task = prepare(config.load(config_path))
        log = task.directory / "events.jsonl"
        (root / "data/0.txt").write_text("changed", encoding="utf8")
        args = ["cache-text", "--config", str(config_path), "--run-dir", str(task.directory), "--run-id"]
        before = log.read_bytes()
        self.assertEqual(main([*args, "other-run"]), 2)
        self.assertEqual(log.read_bytes(), before)
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main([*args, task.run_id]), 2)
        self.assertEqual(stream.getvalue().count('"event":"error"'), 1)
        entries = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
        errors = [item for item in entries if item["event"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["stage"], "cache-text")
        self.assertIn("输入内容发生变化", errors[0]["message"])
        self.assertEqual(summarize_run(task.directory)["status"], "failed")
        self.assertFalse((task.directory / "training.started").exists())

    def test_false_success_from_a_worker_stops_the_sequence(self):
        task = prepare(config.load(self.path))
        with patch("lp_trainer.cli.subprocess.Popen") as child:
            child.return_value.__enter__.return_value.wait.return_value = 0
            self.assertEqual(sequence(task, self.path, False), 2)
            self.assertEqual(child.call_count, 1)
        self.assertEqual(summarize_run(task.directory)["status"], "failed")
        self.assertFalse((task.directory / "training.started").exists())

    def test_supervisor_resume_digest_and_historical_managed_directory_are_checked(self):
        from lp_trainer.validation import preflight

        cfg = config.load(self.path)
        source = self.root / "foreign.safetensors"
        source.write_bytes(b"changed since submit")
        cfg["resume"]["weights"] = str(source)
        with self.assertRaisesRegex(UserError, "SHA-256"):
            preflight(cfg, resume_sha256="0" * 64)
        output = self.root / "existing-managed"
        output.mkdir()
        previous = output / "resolved.json"
        previous.write_bytes(b"old")
        path = self.path.with_name("reused.toml")
        path.write_text(self.path.read_text(encoding="utf8").replace('parent = "runs"',
                                                                    'directory = "existing-managed"'),
                        encoding="utf8")
        with patch("lp_trainer.run.reopen") as reopen:
            self.assertEqual(main(["cache-latents", "--config", str(path), "--run-id", "test",
                                   "--managed"]), 2)
            reopen.assert_not_called()
        self.assertEqual(previous.read_bytes(), b"old")

    def test_managed_stop_works_before_model_acquisition_and_rejects_stale_tokens(self):
        from lp_trainer.control import StageRequest

        run_id = "1" * 32
        token = "2" * 32
        control = self.root / "jobs" / run_id / "control"
        output = self.root / "managed-stop-test"
        request = StageRequest(output, run_id, "cache-latents", control, token)
        control.mkdir(parents=True)
        for wrong in ({"run_id": "other"}, {"token": "3" * 32}, {"stage": "train"}, {"v": True}):
            write_json(request.path, {**request.expected, **wrong})
            self.assertFalse(request.pending())
        write_json(request.path, request.expected)
        text = self.path.read_text(encoding="utf8").replace('parent = "runs"',
                                                          'directory = "managed-stop-test"')
        path = self.path.with_name("desktop.toml")
        path.write_text(text, encoding="utf8")
        args = ["cache-latents", "--config", str(path), "--control-dir", str(control),
                "--run-id", run_id, "--managed"]
        with patch.dict(os.environ, {"LP_STAGE_TOKEN": token}), patch("lp_trainer.run.preflight") as preflight:
            self.assertEqual(main(args), 130)
            preflight.assert_not_called()
        self.assertFalse(output.exists())
        self.assertFalse((control / "cache-latents.done.json").exists())

    def test_desktop_handoff_is_exclusive_and_only_written_after_verification(self):
        from lp_trainer.files import sha256

        task = prepare(config.load(self.path))
        for stage in ("cache-latents", "cache-text", "train"):
            path = task.control / (stage + ".done.json")
            with self.assertRaises(UserError):
                acknowledge_stage(task, stage)
            self.assertFalse(path.exists())
            with task.stage(stage):
                if stage == "train":
                    code = train(task)
                    output = task.directory / "result.json"
                else:
                    kind = stage[6:]
                    code = encode(task, kind)
                    output = task.directory / "cache" / kind / "index.json"
                self.assertEqual(code, 0)
                acknowledge_stage(task, stage)
            self.assertEqual(read_json(path), {"v": 1, "run_id": task.run_id, "stage": stage,
                                               "sha256": sha256(output), **task.selection.ids})
            with self.assertRaises((FileExistsError, UserError)):
                acknowledge_stage(task, stage)

    def test_each_result_is_bound_to_actual_cache_state_and_weights(self):
        task = prepare(config.load(self.path))
        for kind in ("latents", "text"):
            stage = "cache-" + kind
            with task.stage(stage):
                self.assertEqual(encode(task, kind), 0)
            verify_stage(task, stage)
            file = task.directory / "cache" / kind / "index.json"
            data = read_json(file)
            write_json(file, {**data, "run_id": "not-this-run"})
            with self.assertRaisesRegex(UserError, "缓存索引"):
                verify_stage(task, stage)
            write_json(file, data)
        with self.assertRaisesRegex(UserError, "结果记录"):
            verify_stage(task, "train")
        with task.stage("train"):
            self.assertEqual(train(task), 0)
        verify_stage(task, "train")
        manifest = task.directory / "checkpoints/step_00000004/manifest.json"
        data = read_json(manifest)
        for bad in (None, {}, {**data["files"], "state.json": []}):
            write_json(manifest, {**data, "files": bad})
            with self.assertRaisesRegex(UserError, "保存点文件"):
                verify_stage(task, "train")
        write_json(manifest, data)
        weight = task.directory / "exports/same.safetensors"
        weight.rename(weight.with_suffix(".away"))
        with self.assertRaisesRegex(UserError, "最终权重"):
            verify_stage(task, "train")
        (task.directory / "checkpoints/step_00000004/trainable.safetensors").write_bytes(b"")
        with self.assertRaisesRegex(UserError, "保存点文件"):
            verify_stage(task, "train")

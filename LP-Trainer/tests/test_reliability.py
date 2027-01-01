"""Task ownership, stage transitions, intentional interruptions and partial writes."""

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from lp_trainer import checkpoint, config, objectives
from lp_trainer.cache import encode
from lp_trainer.checkpoint import inspect_state
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json, sha256, validate_name, write_json
from lp_trainer.run import prepare, reopen, request_stop, reserve
from tests.fixtures import tiny_pipeline


class ReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.path = tiny_pipeline(cls.root)

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.cfg = config.load(self.path)
        self.cfg["runtime"]["cache_dir"] = str(self.root / "shared")

    def ready(self):
        run = prepare(self.cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        return run

    @staticmethod
    def events(run):
        journal = run.directory / "events.jsonl"
        return [json.loads(line) for line in journal.read_text(encoding="utf8").splitlines()]

    def test_parallel_same_name_and_reserved_device_names(self):
        out = self.cfg["output"]
        first = reserve(out, False)
        existing = first / "weights.safetensors"
        existing.write_bytes(b"original")
        with ThreadPoolExecutor(max_workers=8) as pool:
            dirs = list(pool.map(lambda _: reserve(out, False), range(24)))
        self.assertEqual(len(set([first, *dirs])), 25)
        self.assertEqual(existing.read_bytes(), b"original")
        self.assertTrue(all(not tuple(d.iterdir()) for d in dirs))
        for name in ("CONIN$", "CONOUT$.tmp", "COM¹", "aux .txt", "lpt³"):
            with self.subTest(name), self.assertRaises(UserError):
                validate_name(name, "name")

    def test_bad_control_or_managed_binding_cannot_reserve_output(self):
        out = self.root / "bad-control"
        self.cfg["output"].update(directory=str(out), parent="")
        with (patch("lp_trainer.run.preflight", side_effect=AssertionError("too late")),
              self.assertRaisesRegex(UserError, "控制目录")):
            prepare(self.cfg, run_id="abc", control=self.root / "other" / "control")
        self.assertFalse(out.exists())
        out.mkdir()
        managed = prepare(self.cfg, managed=True, run_id="abc", control=out / "control")
        self.assertEqual(managed.directory, out)
        with self.assertRaises(UserError):
            prepare(self.cfg, managed=True, run_id="abc")
        with managed.stage("cache-latents"), self.assertRaises(UserError), managed.stage("cache-text"):
            self.fail("parallel stages entered")

    def test_stale_stop_and_stale_live_file_cannot_cross_stage_or_pid_reuse(self):
        run = prepare(self.cfg)
        with run.stage("cache-text"):
            first = read_json(run.directory / "active.json")
            request_stop(run.directory)
            self.assertTrue(run.stopping())
        with run.stage("cache-text"):
            second = read_json(run.directory / "active.json")
            self.assertEqual(first["pid"], second["pid"])
            self.assertNotEqual(first["stage_id"], second["stage_id"])
            self.assertFalse(run.stopping())
            write_json(run.control / "stop.request", {**second, "stage": "train"})
            self.assertFalse(run.stopping())
            request_stop(run.directory)
            request_stop(run.directory)
            self.assertTrue(run.stopping())
        write_json(run.directory / "active.json", second)
        with self.assertRaisesRegex(UserError, "没有正在运行"):
            request_stop(run.directory)

    def test_coordinator_and_worker_share_one_stop_across_stage_boundary(self):
        for in_gap in (True, False):
            parent = prepare(self.cfg)
            worker = reopen(self.cfg, parent.directory, parent.run_id)
            with self.subTest(gap=in_gap), parent.coordinate() as session_id:
                with self.assertRaises(UserError), worker.stage("cache-text"):
                    self.fail("foreign worker")
                if in_gap:
                    request_stop(parent.directory)
                with worker.stage("cache-text", sequence_id=session_id):
                    self.assertEqual(worker.stopping(), in_gap)
                    if not in_gap:
                        request_stop(parent.directory)
                    self.assertTrue(worker.stopping())
                self.assertTrue(parent.stopping())
            self.assertFalse((parent.directory / "sequence.json").exists())
            self.assertFalse((parent.directory / "active.json").exists())

    def test_stop_during_accumulation_commits_one_exact_update_and_ema(self):
        self.cfg["training"].update(ema_window=0.5, optimizer="lion", save_every=1)
        baseline = self.ready()
        with baseline.stage("train"):
            self.assertEqual(train(baseline), 0)
        stopped = self.ready()
        objective = objectives.flow_loss
        seen = []

        def interrupt(*args, **kwargs):
            seen.append(len(seen))
            if len(seen) == 1:
                request_stop(stopped.directory)
            return objective(*args, **kwargs)

        with stopped.stage("train"), patch("lp_trainer.objectives.flow_loss", side_effect=interrupt):
            self.assertEqual(train(stopped), 130)
        self.assertEqual(len(seen), 2)
        self.assertEqual([e["step"] for e in self.events(stopped) if e["event"] == "checkpoint"], [1])
        self.assertEqual([e["ema"] for e in self.events(stopped) if e["event"] == "export"], [False, True])
        for i in ("trainable.safetensors", "optimizer/lion.safetensors", "rng/streams.safetensors", "ema.safetensors"):
            a, b = (load_file(r.directory / "checkpoints/step_00000001" / i) for r in (baseline, stopped))
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_stop_during_final_preview_preserves_completed_update(self):
        self.cfg["training"].update(max_steps=1)
        self.cfg["sample"].update(prompts=["cloud"], negative_prompt="rain", at_end=True)
        run = self.ready()

        def interrupt(*_):
            request_stop(run.directory)
            return 0

        with run.stage("train"), patch("lp_trainer.sampling.preview", side_effect=interrupt):
            self.assertEqual(train(run), 130)
        result = read_json(run.directory / "result.json")
        self.assertEqual((result["step"], result["status"], result["saved"]), (1, "stopped", True))
        self.assertTrue((run.directory / "exports/same.safetensors").is_file())
        self.assertEqual(len([e for e in self.events(run) if e["event"] == "checkpoint"]), 1)

    def test_missing_export_or_preexisting_weight_never_yields_success(self):
        self.cfg["training"]["max_steps"] = 1
        run = self.ready()
        with (patch("lp_trainer.methods.lora.LoRABinding.export", return_value=run.directory / "missing"),
              run.stage("train"), self.assertRaisesRegex(UserError, "有效权重")):
            train(run)
        self.assertFalse((run.directory / "result.json").exists())
        self.assertEqual(inspect_state(run.directory / "checkpoints/step_00000001")["step"], 1)
        other = self.ready()
        path = other.directory / "exports/same.safetensors"
        path.parent.mkdir()
        path.write_bytes(b"history")
        old = sha256(path)
        with self.assertRaisesRegex(UserError, "历史训练产物"), other.stage("train"):
            self.fail("old weight reached training")
        self.assertEqual(sha256(path), old)

    def test_repeated_stop_while_writing_checkpoint_does_not_duplicate_save(self):
        self.cfg["training"].update(max_steps=3, save_every=1)
        run = self.ready()
        save = checkpoint._save_tensors
        observed = []

        def interrupt(path, tensors):
            save(path, tensors)
            if path.name == "trainable.safetensors":
                self.assertEqual(path.parent.suffix, ".partial")
                observed.append(path)
                request_stop(run.directory)
                request_stop(run.directory)

        with run.stage("train"), patch("lp_trainer.checkpoint._save_tensors", side_effect=interrupt):
            self.assertEqual(train(run), 130)
        self.assertEqual(len(observed), 1)
        self.assertFalse(observed[0].parent.exists())
        self.assertEqual(inspect_state(run.directory / "checkpoints/step_00000001")["step"], 1)
        self.assertEqual([e["step"] for e in self.events(run) if e["event"] == "checkpoint"], [1])
        self.assertEqual([e["step"] for e in self.events(run) if e["event"] == "export"], [1])

    def test_enospc_while_writing_checkpoint_retains_previous_valid_state(self):
        from lp_trainer.report import summarize_run

        self.cfg["training"].update(max_steps=3, save_every=1)
        run = self.ready()
        store = checkpoint._save_tensors
        calls = 0

        def disk_full(path, tensors):
            nonlocal calls
            if path.name == "trainable.safetensors":
                calls += 1
                if calls == 2:
                    raise OSError(28, "no space left on device")
            store(path, tensors)

        with (run.stage("train"), patch("lp_trainer.checkpoint._save_tensors", side_effect=disk_full),
              self.assertRaisesRegex(OSError, "no space")):
            train(run)
        self.assertFalse((run.directory / "result.json").exists())
        report = summarize_run(run.directory)
        self.assertEqual([entry["step"] for entry in report["checkpoints"]], [1])
        self.assertEqual(report["resume_candidate"], "checkpoints/step_00000001")
        self.assertNotEqual(report["status"], "completed")

    def test_out_of_memory_during_update_keeps_last_committed_state(self):
        from lp_trainer.report import summarize_run

        self.cfg["training"].update(max_steps=3, save_every=1)
        run = self.ready()
        loss = objectives.flow_loss
        previous = run.directory / "checkpoints/step_00000001"

        def exhaust(*args, **kwargs):
            if previous.is_dir():
                raise torch.cuda.OutOfMemoryError("synthetic CUDA out of memory")
            return loss(*args, **kwargs)

        with (run.stage("train"), patch("lp_trainer.objectives.flow_loss", side_effect=exhaust),
              self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "synthetic CUDA")):
            train(run)
        self.assertEqual(inspect_state(previous)["step"], 1)
        self.assertFalse((run.directory / "result.json").exists())
        self.assertFalse((run.directory / "active.json").exists())
        report = summarize_run(run.directory)
        self.assertEqual(report["resume_candidate"], "checkpoints/step_00000001")
        self.assertNotEqual(report["status"], "completed")
        self.assertEqual([e["step"] for e in self.events(run) if e["event"] == "progress"], [1])

    def test_out_of_memory_in_optional_preview_does_not_lose_weights(self):
        self.cfg["training"].update(max_steps=1)
        self.cfg["sample"].update(prompts=["sky"], negative_prompt="rain", at_end=True)
        run = self.ready()
        error = torch.cuda.OutOfMemoryError("synthetic CUDA out of memory")
        with run.stage("train"), patch("lp_trainer.sampling.denoise", side_effect=error):
            self.assertEqual(train(run), 0)
        result = read_json(run.directory / "result.json")
        self.assertEqual((result["status"], result["saved"], result["sample_errors"]), ("completed", True, 1))
        self.assertTrue((run.directory / "exports/same.safetensors").is_file())
        self.assertEqual([e["step"] for e in self.events(run) if e["event"] == "sample_error"], [1])
        self.assertFalse(any(e["event"] == "sample" for e in self.events(run)))

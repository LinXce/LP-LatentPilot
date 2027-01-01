"""Execution identity and compatibility of historical accelerated checkpoint listings."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lp_service.assets import catalog, seal, source, task_detail
from lp_service.recovery import _recheck
from lp_trainer import config
from lp_trainer.artifacts import Archive, inspect_only
from lp_trainer.cache import encode
from lp_trainer.checkpoint import STATE_VERSION
from lp_trainer.components.flow import FAST_MODES
from lp_trainer.core import train
from lp_trainer.files import UserError, sha256
from lp_trainer.identity import execution_mode
from lp_trainer.report import summarize_run
from lp_trainer.run import prepare
from tests.fixtures import tiny_pipeline


class ExecutionTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                         and torch.cuda.is_bf16_supported() and not torch.version.hip, "opt-in CUDA BF16")
    def test_cuda_rank_profile_and_adaptive_stats(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        cfg = config.load(tiny_pipeline(root))
        cfg["lora"]["block_ranks"] = [2, 6]
        cfg["runtime"].update(device="cuda", compute_mode="fast_bf16", base_storage="fp8",
                              kernel_mode="legacy", adaptive_cache=True, auto_offload=True,
                              kernel_profile=True)
        cfg["training"].update(max_steps=4, precision="bf16", optimizer="muon", gradient_checkpointing=True)
        run = prepare(cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        measured = summarize_run(run.directory)["metrics"]
        self.assertEqual(measured["profile_updates"], 3)
        self.assertEqual(measured["profile_cuda"], 1)
        self.assertGreater(measured["profile_forward_ms"], 0.)
        self.assertGreaterEqual(measured["adaptive_checks"], 1)
        self.assertGreaterEqual(measured["adaptive_min_free_mib"], 0.)
        self.assertEqual(run.cfg["lora"]["block_ranks"], [2, 6])

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                         and torch.cuda.is_bf16_supported() and not torch.version.hip, "opt-in CUDA BF16")
    def test_fp8_decode_and_adamw_switches_reach_training_and_report(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = tiny_pipeline(root)
        for decode, update in (("auto", "legacy"), ("legacy", "auto")):
            with self.subTest(decode=decode, update=update):
                cfg = config.load(path)
                cfg["runtime"].update(device="cuda", compute_mode="fast_bf16", base_storage="fp8",
                                      kernel_mode="legacy", fp8_decode=decode)
                cfg["training"].update(max_steps=2, precision="bf16", optimizer="adamw", adamw_update=update)
                run = prepare(cfg)
                for kind in ("latents", "text"):
                    with run.stage("cache-" + kind):
                        self.assertEqual(encode(run, kind), 0)
                with run.stage("train"):
                    self.assertEqual(train(run), 0)
                measured = summarize_run(run.directory)["metrics"]
                self.assertEqual(measured.get("op_adamw_update_used", 0), 2 if update == "auto" else 0)
                self.assertEqual(measured.get("op_fp8_decode_used", 0) > 0, decode == "auto")

    def test_supported_modes_check_the_same_plan_and_optimizer(self):
        args = dict(optimizer="muon", ema_window=.5, gradient_accumulation_steps=2)
        folder = Path("step_00000001")
        for mode in ("deterministic", *FAST_MODES):
            with self.subTest(mode=mode):
                cfg = dict(runtime={"compute_mode": mode}, training=args)
                identity = dict(execution=execution_mode(cfg))
                run = Archive(folder.parent, dict(identity=identity, run_id="id"), cfg, 3, 5)
                state = dict(identity=identity, step=1, run_id="id", state_version=STATE_VERSION,
                             epoch=0, offset=2, optimizer_name="muon", ema=True)
                self.assertFalse(inspect_only(state))
                run.check_binding(folder, state)
                for mutation in ({"offset": 1}, {"epoch": 1}, {"optimizer_name": "adamw"}, {"ema": False}):
                    with self.assertRaises(UserError):
                        run.check_binding(folder, {**state, **mutation})
                self.assertTrue(inspect_only({**state, "state_version": 1}))
                cfg["runtime"]["compute_mode"] = "deterministic" if mode in FAST_MODES else "fast_bf16"
                with self.assertRaisesRegex(UserError, "计算模式"):
                    run.check_binding(folder, state)
        for unsupported in ("deterministic-v1", "fast_int8-v2", "custom-v1", None):
            self.assertTrue(inspect_only(dict(identity={"execution": unsupported}, state_version=STATE_VERSION)))

    def test_current_reports_and_active_tasks_need_no_output_scan(self):
        with patch("lp_service.assets.root", side_effect=AssertionError("unexpected I/O")):
            for device, status, flag in (("cuda", "stopped", False), ("cpu", "stopped", True),
                                         ("cuda", "running", True), ("cuda", "succeeded", False)):
                point = dict(inspect_only=flag, step=2, sha256="hash", id="id", path="example")
                row = dict(status=status, device=device, result=dict(checkpoints=[point]))
                store = SimpleNamespace(get=lambda key, value=row: value)
                self.assertIs(task_detail(store, "test"), row)

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                         and torch.cuda.is_bf16_supported(), "opt-in BF16 GPU")
    def test_cuda_catalog_recovers_old_flags_without_rescanning_weights(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = tiny_pipeline(root)
        for mode in FAST_MODES:
            with self.subTest(mode=mode):
                cfg = config.load(path)
                cfg["runtime"].update(device="cuda", compute_mode=mode, base_storage="int8")
                cfg["training"].update(max_steps=3, precision="bf16")
                run = prepare(cfg)
                for kind in ("latents", "text"):
                    with run.stage("cache-" + kind):
                        self.assertEqual(encode(run, kind), 0)
                with run.stage("train"):
                    self.assertEqual(train(run), 0)
                report = seal(run.run_id, run.directory, summarize_run(run.directory))
                self.assertEqual(report["integrity"], "verified")
                self.assertEqual([x["step"] for x in report["checkpoints"]], [2, 3])
                self.assertFalse(any(item["inspect_only"] for item in report["checkpoints"]))
                # Legacy service reports persisted the flag even for current state formats.
                for item in report["checkpoints"]:
                    item["inspect_only"] = True
                row = dict(id=run.run_id, status="succeeded", result=report, plan={"total_steps": 3},
                           directory=str(run.directory), device="cuda")
                store = SimpleNamespace(get=lambda key, value=row: value,
                                        snapshot=lambda key, config=cfg: dict(config=config))
                with patch("lp_trainer.checkpoint.sha256", wraps=sha256) as digest:
                    items = catalog(store, run.run_id)["checkpoints"]
                    self.assertFalse(any(item["inspect_only"] for item in items))
                    self.assertEqual([c.args[0].name for c in digest.call_args_list], ["state.json"] * 2)
                self.assertIsNone(task_detail(store, run.run_id)["result"]["resume_candidate"])
                row["status"] = report["status"] = "stopped"
                summary = task_detail(store, run.run_id)["result"]
                self.assertEqual(summary["resume_candidate"], items[0]["path"])
                self.assertEqual(summary["checkpoints"], items)
                self.assertTrue(all(item["inspect_only"] for item in report["checkpoints"]))
                self.assertIsNone(report["resume_candidate"])
                self.assertEqual(_recheck(store, row, report)["id"], items[0]["id"])
                _, selected, folder = source(store, run.run_id, items[0]["id"], ("checkpoints",))
                self.assertFalse(selected["inspect_only"])
                # Listing reads only headers. Mandatory integrity checks catch same-size damage.
                tensor = folder / "trainable.safetensors"
                payload = tensor.read_bytes()
                tensor.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
                self.assertIsNone(_recheck(store, row, report)["id"])
                tensor.write_bytes(payload)
                (folder / "state.json").write_bytes(b"{}")
                self.assertTrue(catalog(store, run.run_id)["checkpoints"][0]["inspect_only"])
                (folder / "manifest.json").unlink()
                self.assertTrue(catalog(store, run.run_id)["checkpoints"][0]["inspect_only"])

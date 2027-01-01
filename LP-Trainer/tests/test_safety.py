"""Exercises real publish/rotate/report/restore paths in isolated, disposable runs."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json, write_json
from lp_trainer.report import summarize_run
from lp_trainer.run import prepare, request_stop
from lp_trainer.safety import CheckpointPolicy
from tests.fixtures import tiny_pipeline


class SafetyTests(unittest.TestCase):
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
        self.cfg["training"].update(max_steps=6, save_every=1, checkpoint_keep=1, optimizer="muon", ema_window=.5)

    def ready(self):
        run = prepare(self.cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        return run

    def finish(self, run, expected=0):
        with run.stage("train"):
            self.assertEqual(train(run), expected)
        report = summarize_run(run.directory)
        self.assertEqual(report["integrity"], "verified", report["issues"])
        return report

    def test_timed_only_and_interval(self):
        self.cfg["training"].update(save_every=0, checkpoint_minutes=1, checkpoint_at_end=False)
        run = self.ready()
        policy = CheckpointPolicy(run, {})
        with patch("lp_trainer.safety.time.monotonic", return_value=policy.last + 59.9):
            self.assertFalse(policy.timed())
        with patch("lp_trainer.safety.time.monotonic", return_value=policy.last + 60):
            self.assertTrue(policy.timed())
        with patch.object(CheckpointPolicy, "timed", return_value=True):
            report = self.finish(run)
        self.assertEqual([(s["step"], s["purpose"]) for s in report["checkpoints"]], [(5, "timer")])
        self.assertEqual([e["step"] for e in report["exports"]], [6, 6])
        self.assertEqual(report["retired_count"], 4)

    def test_manual_final_and_weights_survive_cleanup(self):
        run = self.ready()
        run.boundary = lambda run, step, save, preview: save() if step == 2 else None
        report = self.finish(run)
        self.assertEqual([s["step"] for s in report["checkpoints"]], [2, 5, 6])
        self.assertEqual(report["retired_count"], 3)
        self.assertEqual(len(report["exports"]), 12)
        (run.directory / "checkpoints/step_00000005/state.json").unlink()
        self.assertEqual(summarize_run(run.directory)["integrity"], "failed")

    def test_abort_and_restore_with_new_policy_preserves_muon_ema(self):
        baseline = self.ready()
        self.finish(baseline)
        run = self.ready()
        run.boundary = lambda run, step, save, preview: request_stop(run.directory) if step == 3 else None
        report = self.finish(run, 130)
        self.assertEqual(report["resume_candidate"], "checkpoints/step_00000003")
        self.cfg["resume"]["state"] = str(run.directory / report["resume_candidate"])
        self.cfg["training"].update(checkpoint_keep=0, checkpoint_minutes=15, checkpoint_reserve_gib=.1)
        restored = self.ready()
        self.finish(restored)
        for name in ("trainable", "ema", "optimizer/muon", "rng/streams"):
            def read(r, name=name):
                return load_file(r.directory / f"checkpoints/step_00000006/{name}.safetensors")
            a, b = read(baseline), read(restored)
            self.assertEqual(set(a), set(b))
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_unknown_content_is_never_removed(self):
        run = self.ready()
        def add_file(run, step, save, preview):
            if step == 1:
                (run.directory / "checkpoints/step_00000001/optimizer/notes").write_bytes(b"preserve")
        run.boundary = add_file
        report = self.finish(run)
        self.assertEqual(len(report["checkpoints"]), 6)
        self.assertEqual((run.directory / "checkpoints/step_00000001/optimizer/notes").read_bytes(), b"preserve")

    def test_linked_state_does_not_get_retired(self):
        run = self.ready()
        original = run.directory / "checkpoints/step_00000001/trainable.safetensors"
        linked = run.directory / "linked.safetensors"

        def link(run, step, save, preview):
            if step == 1:
                try:
                    linked.hardlink_to(original)
                except OSError as exc:
                    self.skipTest(f"test volume lacks hard link support: {exc}")

        run.boundary = link
        report = self.finish(run)
        self.assertEqual(len(report["checkpoints"]), 6)
        self.assertTrue(original.samefile(linked))
        self.assertNotIn("retired_count", report)

    def test_invalid_retirement_chain_cannot_explain_missing_states(self):
        run = self.ready()
        report = self.finish(run)
        self.assertEqual(report["retired_count"], 4)
        receipt = run.directory / "checkpoints/.retired/00000004.json"
        info = read_json(receipt)
        self.assertEqual(info["successor"], 5)
        # A terminal export is not an automatic successor.
        write_json(receipt, {**info, "successor": 6})
        report = summarize_run(run.directory)
        self.assertEqual(report["integrity"], "failed")
        self.assertNotIn("retired_count", report)
        self.assertTrue(any("自动清理记录" in issue for issue in report["issues"]))

    def test_corrupt_successor_preserves_old(self):
        run = self.ready()
        original = run.emit
        def corrupt(kind, **values):
            original(kind, **values)
            if kind == "checkpoint" and values["step"] == 2:
                (run.directory / values["path"] / "state.json").write_bytes(b"bad")
        run.emit = corrupt
        with run.stage("train"), self.assertRaisesRegex(UserError, "损坏"):
            train(run)
        result = summarize_run(run.directory)
        self.assertEqual(result["resume_candidate"], "checkpoints/step_00000001")
        self.assertEqual(result["integrity"], "failed")

    def test_low_disk_stops_at_safe_boundary(self):
        self.cfg["training"].update(checkpoint_reserve_gib=2, save_every=0)
        run = self.ready()
        with patch("lp_trainer.safety.shutil.disk_usage", return_value=SimpleNamespace(free=2**31)):
            report = self.finish(run, 130)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["metrics"]["disk_guard"], 1)
        self.assertEqual(report["checkpoints"][0]["purpose"], "disk")
        self.assertEqual(read_json(run.directory / "result.json")["step"], 1)

    def test_disabled_never_probes_disk_or_prunes(self):
        self.cfg["training"]["checkpoint_keep"] = 0
        run = self.ready()
        with patch("lp_trainer.safety.shutil.disk_usage", side_effect=AssertionError):
            report = self.finish(run)
        self.assertEqual(len(report["checkpoints"]), 6)
        self.assertNotIn("retired_count", report)

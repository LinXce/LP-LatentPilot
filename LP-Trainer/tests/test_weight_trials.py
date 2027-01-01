import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lp_service.errors import Problem
from lp_service.sampling_history import recent_reports
from lp_service.trials import Trials, quote
from lp_trainer.files import UserError, write_json
from lp_trainer.weight_trials import combinations, options


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"components": {"base_model": "moss_image_base", "adapter": "lora"},
                    "sample": {"every_steps": 10, "use_ema": True}}
        self.form = dict(seed=42, steps=2, guidance=1, negative_prompt="red",
                         prompts=[dict(prompt="blue", width=64, height=64)])
        self.body = {"assets": ["id1"], "strengths": [1], "baseline": True, "sample": self.form}

    def original(self, key="run"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        folder = home / "original"
        (folder / "exports").mkdir(parents=True)
        write_json(folder / "resolved.json", {"run_id": key})
        (folder / "exports" / "test.safetensors").write_bytes(b"demo")
        store = Mock(home=home)
        store.get.return_value = dict(id=key, status="succeeded", device="cpu", directory=str(folder))
        cfg = {**self.cfg, "output": {"parent": str(home)}}
        store.snapshot.return_value = {"config": cfg, "identity": {"model": "local"}}
        return store

    def test_limits_and_matched_seed_rows(self):
        self.assertEqual(len(combinations(["alpha", "beta"], [1, -1], True, 2)), 5)
        for strengths in [[], [0], [0.6, 0.6], [True], ["0.5"], [float("nan")], [float("inf")]]:
            with self.assertRaises(UserError):
                combinations(["id"], strengths, False, 1)
        with self.assertRaises(UserError):
            combinations(["id"], [1], True, 33)
        for change in [dict(seed=2**32), dict(steps=False), dict(steps=201), dict(negative_prompt="\0"),
                      dict(prompts=[]), dict(prompts=[dict(prompt="x", width=65, height=64)])]:
            with self.assertRaises(UserError):
                options(self.cfg, {**self.form, **change})
        value = options(self.cfg, self.form)
        self.assertFalse(value["use_ema"])
        self.assertFalse(value["every_steps"])
        self.assertEqual(self.cfg["sample"]["every_steps"], 10)

    def test_single_base_sample_is_explicit_and_never_starts_from_an_empty_selection(self):
        store = self.original()
        original = store.get.return_value["directory"]
        body = {**self.body, "assets": [], "strengths": []}
        plan = quote(store, "run", body)
        self.assertEqual((plan["count"], plan["iterations"]), (1, 2))
        self.assertEqual(plan["variants"], [{"asset": "", "strength": 0}])
        for change in ({"baseline": False}, {"baseline": 1}, {"strengths": [1]},
                       {"sample": {**self.form, "prompts": self.form["prompts"] * 2}}):
            with self.assertRaises(UserError):
                quote(store, "run", {**body, **change})
        store.get.return_value["directory"] = ""
        with self.assertRaises(Problem):
            quote(store, "run", body)
        store.get.return_value.update(directory=original, status="succeeded")
        trials = Trials(store)
        store.active_count.return_value = 1
        store.operation = ""
        with self.assertRaises(Problem) as err:
            trials.start("run", {"plan": body, "confirm": plan["confirm"]})
        self.assertEqual(err.exception.status, 409)
        self.assertIsNone(trials.thread)

    def test_inputs_are_small_read_only_and_keep_history_on_snapshot_failure(self):
        with TemporaryDirectory() as folder:
            key = "f" * 32
            store = self.original(key)
            store.home = Path(folder)
            trials = Trials(store)
            verified = {"id": "1", "sha256": "digest", "path": "exports/test.safetensors", "bytes": 4}
            exports = [verified, {**verified, "id": "2", "inspect_only": True}, {"id": "3"}]
            store.get.return_value.update(status="stopped", result={"exports": exports, "samples": ["omit"]})
            store.snapshot.return_value["config"]["sample"] = {**self.form, "every_steps": 1}
            store.snapshot.return_value.update(flow="unused", sources="unused")
            self.assertEqual(trials.inputs(key), {"base": True, "sample": self.form,
                                                  "exports": [verified], "recent": []})
            trials.view = {"run": key, "id": "1" * 32, "created": 101, "phase": "encoding"}
            self.assertEqual(trials.inputs(key)["active"], "1" * 32)
            trials.view["phase"] = "complete"
            store.snapshot.side_effect = Problem("bad snapshot")
            result = trials.inputs(key)
            self.assertEqual(result["error"], "bad snapshot")
            self.assertNotIn("active", result)
            self.assertEqual(result["recent"][0]["id"], "1" * 32)
            self.assertEqual(list(Path(folder).iterdir()), [])
            store.get.return_value["status"] = "running"
            with self.assertRaises(Problem) as err:
                trials.inputs(key)
            self.assertEqual(err.exception.status, 409)

    def test_recent_reports_skip_moved_entries_and_bound_path_checks(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            self.assertEqual(recent_reports(parent / "absent"), {})
            for i in range(15):
                directory = parent / f"{i:032x}"
                directory.mkdir()
                if i != 13:
                    write_json(directory / "report.json", {})
            # A directory can be moved or replaced after the initial listing.
            with patch("lp_service.sampling_history.plain_path") as check:
                check.side_effect = [UserError("redirected"), *(parent / f"{i:032x}" / "report.json"
                                                              for i in (13, 12, 11))]
                result = recent_reports(parent, limit=2)
                self.assertEqual(len(result), 2)
                self.assertEqual(check.call_count, 4)

    def test_reused_output_directory_is_not_a_source_for_the_old_task(self):
        key = "f" * 32
        store = self.original(key)
        row = store.get.return_value
        item = {"id": "id1", "sha256": "digest", "path": "exports/test.safetensors", "bytes": 4}
        row["result"] = {"exports": [item]}
        trials = Trials(store)
        self.assertEqual(trials.inputs(key)["exports"], [item])
        # A valid-looking replacement has the same filename and size, but a different run ID.
        write_json(Path(row["directory"]) / "resolved.json", {"run_id": "a" * 32})
        view = trials.inputs(key)
        self.assertFalse(view["base"])
        self.assertEqual(view["exports"], [])
        self.assertEqual(view["missing"], [item])
        self.assertIn("unavailable", view)
        with self.assertRaises(Problem) as err:
            quote(store, key, self.body)
        self.assertEqual(err.exception.status, 409)

    def test_model_verification_progress_contains_byte_counts_without_paths(self):
        from lp_service.trial_worker import verification

        with patch("lp_service.trial_worker.send") as send:
            verification("model_plan", paths=["local"])
            send.assert_not_called()
            verification("model_reading", bytes=123, total=456, file="local")
            send.assert_called_once_with("verifying", model_bytes=123, model_total=456)
            verification("model_verified", bytes=456, total=456, component="transformer")
            send.assert_called_with("verifying", model_bytes=456, model_total=456)

    def test_poll_does_not_duplicate_long_prompts_or_mutate_saved_plan(self):
        trials = Trials(Mock(home=Path.cwd()))
        key, job = "1" * 32, "2" * 32
        trials.view = dict(id=job, run=key, plan=self.body, phase="drawing", variants=[], images=[])
        progress = trials.get(key, job, progress=True)
        self.assertEqual(set(progress), {"id", "run", "phase", "images"})
        progress["images"].append({})
        self.assertEqual(trials.get(key, job)["plan"], self.body)
        self.assertFalse(trials.get(key, job)["images"])

    def test_confirmation_covers_contents_and_order_before_start(self):
        store = self.original()
        row = store.get.return_value
        row["result"] = {"exports": [{"id": "id1", "sha256": "pin", "path": "exports/test.safetensors", "bytes": 4}]}
        trials = Trials(store)
        check = quote(store, "run", self.body)
        self.assertEqual((check["count"], check["iterations"]), (2, 4))
        for changes in [{"baseline": False}, {"strengths": [0.8]}, {"sample": {**self.form, "seed": 100}}]:
            with self.assertRaises(Problem) as error:
                trials.start("run", {"plan": {**self.body, **changes}, "confirm": check["confirm"]})
            self.assertEqual(error.exception.status, 409)
        row["result"]["exports"][0]["sha256"] = "different"
        with self.assertRaises(Problem):
            trials.start("run", {"plan": self.body, "confirm": check["confirm"]})
        self.assertIsNone(trials.thread)
        for key in ("..", "not-real", "1" * 30 + "/x"):
            with self.assertRaises(Problem):
                trials.folder(key, "3" * 32)

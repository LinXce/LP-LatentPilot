"""No network. Feed a generated tiny tokenizer to the real transfer, digest and preparation code."""

import copy
import hashlib
import io
import os
import tempfile
import unittest
import uuid
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    from lp_service.checks import Checks
except ImportError:
    raise unittest.SkipTest("service tests require optional dependencies") from None

from lp_service.compiler import compile_branch
from lp_service.errors import Problem
from lp_service.inspection import authorized, check_data, check_inputs, check_plan, inspect_branch
from lp_service.native import import_native
from lp_service.resources import Roots
from lp_service.runner import run_stages
from lp_service.store import Store
from lp_service.submission import submit
from lp_service.worker import execute
from lp_trainer.files import UserError
from lp_trainer.models.discovery import CATALOG
from lp_trainer.models.scope import limited_to
from lp_trainer.validation import preflight
from tests.fixtures import tiny_pipeline


class Controlled(io.BytesIO):
    def __init__(self, payload, offset):
        super().__init__(payload[offset:])
        self.status = 206 if offset else 200
        self.headers = {"Content-Range": f"bytes {offset}-{len(payload) - 1}/{len(payload)}"}


class PartialPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = self.p = Path(tmp.name).resolve()
        file = tiny_pipeline(p)
        (p / "runs").mkdir()
        self.roots = Roots(
            p / "home",
            [("models", p / "model"), ("data", p / "data"), ("output", p / "runs"), ("imports", p)],
        )
        self.flow = import_native(
            self.roots, file.read_text(encoding="utf8"), self.roots.reference(p, ["imports"])
        )
        self.comp = compile_branch(self.roots, self.flow, "train")
        path = p / "model/tokenizer/tokenizer.json"
        self.content = path.read_bytes()
        self.name = "tokenizer/tokenizer.json"
        path.rename(p / "source")
        spec = {"size": len(self.content), "sha256": hashlib.sha256(self.content).hexdigest()}
        catalog = copy.deepcopy(CATALOG["base"])
        catalog["files"][self.name] = spec
        self.enterContext(patch.dict(CATALOG, base=catalog))
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"))
        self.requests = []
        self.enterContext(patch("lp_trainer.models.transfer.urlopen", side_effect=self.respond))
        self.view, self.identity = inspect_branch(self.roots, self.comp)
        self.assertEqual(self.view["models"]["missing"], [self.name])
        self.assertEqual(self.requests, [])
        self.destination = Path(self.identity["model"]["missing"][self.name]["path"])

    def respond(self, request, timeout):
        self.assertTrue(request.full_url.endswith("/" + self.name))
        header = request.get_header("Range")
        self.requests.append(header)
        return Controlled(self.content, int(header[6:-1]) if header else 0)

    @contextmanager
    def scope(self, approve):
        i = self.identity
        with limited_to(
            authorized(self.roots),
            lambda p: check_plan(i, p, approve),
            lambda c: check_inputs(i, c),
            lambda r, t: check_data(i, r, t),
        ):
            yield

    def test_incompatible_local_projection_blocks_missing_tokenizer_before_partial_hash(self):
        from lp_service.errors import Problem

        rt = next(n for n in self.flow["nodes"] if n["kind"] == "runtime")
        rt["params"].update({"runtime.device": "cuda", "training.precision": "bf16",
                             "runtime.compute_mode": "fast_int8", "runtime.base_storage": "native"})
        with patch("lp_service.devices.accelerator", return_value=None):
            comp = compile_branch(self.roots, self.flow, "train")
            with patch("lp_service.inspection.verification_reader", side_effect=AssertionError):
                with self.assertRaises(Problem) as exc:
                    inspect_branch(self.roots, comp)
        self.assertEqual(exc.exception.info["code"], "projection_conflict")
        self.assertEqual(exc.exception.info["adjustment"], {"runtime.base_storage": "int8"})
        self.assertFalse(self.destination.exists())
        self.assertFalse(self.requests)

    def test_partial_progress_counts_only_local_files_without_acquiring_missing_ones(self):
        from lp_trainer.models.inventory import LiveVerification

        samples = []
        progress = LiveVerification(lambda kind, **data: samples.append((kind, data)))
        with patch("lp_trainer.models.inventory._LARGE", 1):
            view, identity = inspect_branch(self.roots, self.comp, emit=progress)
        self.assertEqual(view["state"], "download")
        self.assertEqual(identity, self.identity)
        total = sum(Path(file).stat().st_size for file in identity["hashes"])
        self.assertEqual(progress.read, total)
        self.assertTrue(samples)
        self.assertTrue(all(kind == "model_reading" and data["total"] == total for kind, data in samples))
        self.assertFalse(self.requests)
        self.assertFalse(self.destination.exists())

    def test_token_plan_deferred_until_consented_acquisition(self):
        train = next(n for n in self.flow["nodes"] if n["kind"] == "train")["params"]
        train.pop("training.max_steps", None)
        train.update({"training.max_epochs": 2, "training.batch_size": 4,
                      "training.dynamic_batch_size": True, "training.max_batch_tokens": 34})
        comp = compile_branch(self.roots, self.flow, "train")
        view, identity = inspect_branch(self.roots, comp)
        self.assertIn("plan_pending", view)
        checks = Checks(self.roots)
        self.addCleanup(checks.close)
        checks.records["ok"] = {"view": view, "identity": identity}
        store = Store(self.roots.home)
        body = {"flow": self.flow, "target": "train", "request_id": uuid.uuid4().hex, "check_id": "ok"}
        with self.assertRaises(Problem):
            submit(store, checks, body)
        view["state"] = "ready"
        with self.assertRaisesRegex(Problem, "训练计划不完整"):
            submit(store, checks, body)
        view["state"] = "download"
        key = submit(store, checks, {**body, "allow_download": True})
        submitted = store.snapshot(key)
        self.assertTrue(submitted["plan"]["pending"])
        self.assertEqual(store.get(key)["plan"]["total_steps"], 0)
        self.assertFalse(self.requests)
        actor = store.claim(key)

        # Keep the fake tokenizer transfer in this process. Exercise the real
        # stage code, event parser and completion receipts.
        def same_process(module, home, run_id, owner, log, *, stage, token):
            with patch.dict(os.environ, LP_STAGE_TOKEN=token), redirect_stdout(io.StringIO()) as stdout:
                code = execute(store, run_id, stage, owner, token)
            log.write(stdout.getvalue().encode())
            return SimpleNamespace(poll=lambda: code, wait=lambda: code, returncode=code)

        with patch("lp_service.runner.spawn", side_effect=same_process):
            run_stages(store, key, actor)
        row = store.get(key)
        self.assertEqual(row["status"], "succeeded", row["error"])
        self.assertEqual(self.requests, [None])
        self.assertEqual(store.snapshot(key), submitted)
        self.assertEqual(row["plan"]["total_epochs"], 2)
        self.assertEqual(row["progress"]["step"], row["plan"]["steps_per_epoch"] * 2)
        events = store.events(key)
        self.assertEqual([e["plan"] for e in events if e["event"] == "plan"], [row["plan"]])
        self.assertEqual(len(store.events(key, metrics=True)), row["plan"]["total_steps"])

    def test_partial_download_only_after_consent_and_resume(self):
        checks = Checks(self.roots)
        self.addCleanup(checks.close)
        checks.records["ok"] = {"view": {**self.view, "scope": "train"}, "identity": self.identity}
        store = Store(self.roots.home)
        body = {"flow": self.flow, "target": "train", "request_id": uuid.uuid4().hex, "check_id": "ok"}
        with self.assertRaises(Problem):
            submit(store, checks, body)
        key = submit(store, checks, {**body, "allow_download": True})
        self.assertTrue(store.snapshot(key)["approved"])
        with self.scope(False), self.assertRaisesRegex(UserError, "未获"):
            preflight(self.comp.cfg, acquire=True)
        self.assertEqual(self.requests, [])
        tmp = self.destination.with_suffix(".json.part")
        tmp.parent.mkdir(parents=True)
        tmp.write_bytes(self.content[:13])
        with self.scope(True):
            checked = preflight(self.comp.cfg, acquire=True)
            self.assertTrue(checked.manifest)
            self.assertEqual(self.requests, ["bytes=13-"])
            self.assertEqual(self.destination.read_bytes(), self.content)
            self.assertFalse(tmp.exists())
            preflight(self.comp.cfg, acquire=True)
            self.assertEqual(self.requests, ["bytes=13-"])

    def test_offline_expanded_plan_and_changed_local_model(self):
        with self.scope(True):
            with patch.dict(os.environ, HF_HUB_OFFLINE="1"), self.assertRaises(UserError):
                preflight(self.comp.cfg, acquire=True)
            old = self.p / "model/tokenizer/tokenizer_config.json"
            moved = old.rename(self.p / "tokenizer_config.bak")
            with self.assertRaisesRegex(UserError, "范围发生变化"):
                preflight(self.comp.cfg, acquire=True)
            moved.rename(old)
            old.write_bytes(old.read_bytes() + b" ")
            with self.assertRaisesRegex(UserError, "本地模型内容"):
                preflight(self.comp.cfg, acquire=True)
        self.assertEqual(self.requests, [])

    def test_change_caption_blocks_network(self):
        (self.p / "data/0.txt").write_text("new", encoding="utf8")
        with self.scope(True), self.assertRaisesRegex(UserError, "文本标签发生变化"):
            preflight(self.comp.cfg, acquire=True)
        self.assertEqual(self.requests, [])

    def test_corrupt_bytes_are_never_published(self):
        self.content = b"x" * len(self.content)
        with self.scope(True), self.assertRaisesRegex(UserError, "校验失败"):
            preflight(self.comp.cfg, acquire=True)
        self.assertFalse(self.destination.exists())
        self.assertEqual(len(self.requests), 2)

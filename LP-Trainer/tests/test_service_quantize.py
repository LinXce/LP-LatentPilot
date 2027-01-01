"""Library and private worker checks, including refusal, cancellation and an end-to-end copy."""

import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service import model_packing, model_quantize, model_scan
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None
from lp_trainer.files import UserError, sha256


class Quantize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .fixtures import tiny_pipeline
        cls.dataset = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        tiny_pipeline(cls.dataset)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        home = self.root / "服务"
        self.roots = Roots(home)
        self.dest = self.root / "独立目录"
        self.dest.mkdir()
        self.folder = self.roots.add("models", self.dest)
        self.lib = Library(Store(home), self.roots)
        params = []
        for name in ("甲", "乙"):
            folder = self.root / name
            shutil.copytree(self.dataset / "model", folder)
            ref = self.roots.add("models", folder)
            params.append({"name": name, "params": {"components.base_model": "moss_image_base", "model.root": ref}})
        saved = self.lib.save(dict(kind="model", name="共用模型", collection=dict(primary=0, entries=params)))
        self.original = self.lib.read(saved["id"])
        self.input = dict(id=saved["id"], revision=1, index=1, folder=self.folder, mode="int8")
        self.service = model_quantize.Quantizer(self.lib)
        self.addCleanup(self.service.close)

    def preview(self, **changes):
        return model_packing.prepare(self.lib, {**self.input, **changes})

    def start(self, plan):
        return self.service.start({**plan.review["request"], "proof": plan.review["proof"]})

    def finish(self):
        self.service.worker.join(timeout=35)
        self.assertFalse(self.service.worker.is_alive())
        self.assertFalse(self.lib.store.operation)
        return self.service.progress()

    def test_real_copy_uses_selected_group_and_remains_separate(self):
        plan = self.preview()
        self.assertEqual(plan.review["source"], {"FP32": 12})
        self.assertFalse(any(self.dest.iterdir()))
        stamps = {p: sha256(p) for p in plan.plan.inputs}
        self.assertEqual(self.start(plan)["status"], "running")
        result = self.finish()
        self.assertEqual(result["status"], "complete", result)
        self.assertFalse(result.get("warning"), result)
        self.assertEqual(result["total"], Path(result["path"]).stat().st_size)
        self.assertEqual(stamps, {p: sha256(p) for p in stamps})
        self.assertEqual(self.original, self.lib.read(self.input["id"]))
        copy = self.lib.read(result["item"]["id"])
        self.assertEqual(copy["payload"]["model.root"], self.original["collection"]["entries"][1]["params"]["model.root"])
        checked = model_scan.verify(self.roots, copy["payload"])
        self.assertTrue(checked["proof"])
        self.assertEqual(next(k for k in checked["parts"] if k["kind"] == "transformer")["precision"], "INT8")
        with self.assertRaisesRegex(Problem, "同名"):
            self.start(plan)
        with self.assertRaisesRegex(UserError, "二次量化"):
            self.preview(id=copy["id"], index=0)
        self.assertEqual(self.lib.store.active_count(), 0)

    def test_text_encoder_is_independent_and_can_be_combined_with_a_packed_dit(self):
        original = self.preview()
        self.start(original)
        dit = self.finish()
        self.assertEqual(dit["status"], "complete", dit)
        saved = self.lib.read(dit["item"]["id"])
        before = saved["payload"]
        plan = self.preview(id=saved["id"], revision=saved["revision"], index=0,
                            mode="fp8", component="text_encoder")
        self.assertEqual(plan.review["request"]["component"], "text_encoder")
        self.assertEqual(plan.review["count"], 7)
        self.assertEqual(plan.plan.component, "text_encoder")
        stamps = {p: sha256(p) for p in plan.plan.inputs}
        self.start(plan)
        ready = self.finish()
        self.assertEqual(ready["status"], "complete", ready)
        self.assertFalse(ready.get("warning"), ready)
        path = Path(ready["path"])
        self.assertEqual(path.parent.name, "text_encoder")
        self.assertEqual(path.stat().st_size, plan.review["output_bytes"])
        self.assertTrue((path.parent / "config.json").is_file())
        self.assertEqual(stamps, {p: sha256(p) for p in stamps})
        combined = self.lib.read(ready["item"]["id"])
        self.assertEqual(self.lib.read(saved["id"]), saved)
        params = combined["payload"]
        self.assertEqual(before, {k:v for k,v in params.items() if k != "model.text_encoder"})
        checked = model_scan.verify(self.roots, params)
        self.assertTrue(checked["proof"])
        parts = {x["kind"]: x["precision"] for x in checked["parts"]}
        self.assertEqual(parts["text_encoder"], "FP8 E4M3")
        self.assertEqual(parts["transformer"], "INT8")
        with self.assertRaisesRegex(UserError, "二次量化"):
            self.preview(id=combined["id"], index=0, component="text_encoder")
        self.assertEqual(self.lib.store.active_count(), 0)

    def test_component_is_bound_to_confirmation_and_text_formats(self):
        plan = self.preview()
        with self.assertRaisesRegex(Problem, "重新预览"):
            self.service.start({**self.input, "component": "text_encoder", "proof": plan.review["proof"]})
        with self.assertRaisesRegex(UserError, "文本编码器"):
            self.preview(component="text_encoder", mode="nvfp4")
        with self.assertRaisesRegex(UserError, "256"):
            self.preview(component="text_encoder", mode="int8_convrot")
        for invalid in ("vae", "../transformer", None, ["text_encoder"]):
            with self.assertRaises(Problem):
                self.preview(component=invalid)
        self.assertFalse(any(self.dest.iterdir()))

    def test_changed_proof_unsupported_location_and_busy_queue(self):
        plan = self.preview()
        for changes in (dict(index=0), dict(mode="fp8"), dict(folder=""), dict(proof="bad")):
            with self.assertRaisesRegex(Problem, "重新预览"):
                self.service.start({**self.input, "proof": plan.review["proof"], **changes})
        for changes in (dict(index=2), dict(index=True), dict(revision=0), dict(folder=str(self.root)),
                        dict(folder=self.folder + "/.."), dict(folder=self.folder + "/missing")):
            with self.assertRaises(Problem):
                self.preview(**changes)
        with patch.object(self.lib.store, "active_count", return_value=1):
            with self.assertRaisesRegex(Problem, "空闲"):
                self.start(plan)
        with self.lib.store.idle_operation("测速"):
            with self.assertRaisesRegex(Problem, "空闲"):
                self.start(plan)
        with patch("lp_service.model_packing.shutil.disk_usage", return_value=shutil.disk_usage(self.dest)._replace(free=0)):
            self.assertFalse(self.preview().review["sufficient"])
            with self.assertRaisesRegex(Problem, "空间"):
                self.start(plan)
        self.assertFalse(any(self.dest.iterdir()))

    def test_cancel_partial_job_and_handle_concurrent_requests(self):
        plan = self.preview()
        entered, release = threading.Event(), threading.Event()
        def fake(home, scratch, module, prefix, data, update, canceled, fallback):
            (scratch / "partial").write_bytes(b"not a weight")
            entered.set()
            release.wait(timeout=5)
            raise Problem(fallback)
        with patch("lp_service.model_quantize.execute", side_effect=fake):
            job = self.start(plan)["job"]
            self.assertTrue(entered.wait(timeout=5))
            try:
                with self.assertRaises(Problem):
                    self.start(plan)
                with self.assertRaises(Problem):
                    self.service.cancel("wrong-job")
                self.assertEqual(self.service.cancel(job)["phase"], "canceling")
            finally:
                release.set()
            self.assertEqual(self.finish()["status"], "canceled")
        self.assertFalse(any(self.dest.iterdir()))
        self.assertEqual(self.lib.listing("model")["total"], 1)

    def test_publish_race_never_overwrites_destination(self):
        plan = self.preview()
        def write_before_publish(home, scratch, module, prefix, data, update, canceled, fallback):
            from lp_trainer.components.registry import REGISTRY
            from lp_trainer.models.packing_writer import write
            report = write(REGISTRY.models[plan.plan.base], plan.plan, scratch / "transformer")
            plan.target.mkdir()
            (plan.target / "original").write_bytes(b"original")
            return report
        with patch("lp_service.model_quantize.execute", side_effect=write_before_publish):
            self.start(plan)
            self.assertEqual(self.finish()["status"], "failed")
        self.assertEqual((plan.target / "original").read_bytes(), b"original")
        self.assertEqual(list(self.dest.iterdir()), [plan.target])
        self.assertEqual(self.lib.listing("model")["total"], 1)

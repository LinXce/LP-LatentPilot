"""Isolated inventory and stable model references. All weights are small CPU fixtures."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service import model_locations, model_repair, model_scan, onboarding
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.library_content import model_config
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class Manager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .fixtures import tiny_pipeline

        cls.data = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        tiny_pipeline(cls.data)

    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.bundle = self.temp / "便携版"
        self.app = self.bundle / "ComfyUI"
        self.pipe = self.app / "models"
        self.disk = self.temp / "new"
        self.disk.mkdir()
        shutil.copytree(self.data / "model", self.pipe)
        self.home = self.temp / "service"
        self.roots = Roots(self.home)
        self.src = self.roots.add("models", self.bundle)
        self.folder = self.roots.add("models", self.disk)
        self.lib = Library(Store(self.home), self.roots)
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.enterContext(patch("lp_trainer.models.inventory.sha256", side_effect=AssertionError("hash")))

    def _base(self, *refs):
        scan = model_scan.scan(self.roots, [self.src, *refs])
        return next(row for row in scan["models"] if row["id"] == "moss_image_base")

    def _workflow(self, params):
        flow = dict(id="id", revision=1, name="图", target="", format=1, edges=[],
                    nodes=[dict(id="m", kind="model", version=1, params=params, x=0, y=1)])
        return self.lib.save(dict(kind="workflow", name="练习", payload=flow))["id"]

    def test_comfy_external_opt_in_and_deduplicate(self):
        remote = self.temp / "外部"
        remote.mkdir()
        (self.pipe / "vae").rename(remote / "vae")
        (self.app / "extra_model_paths.yaml").write_text(
            "local:\n  base_path: ../../外部\n  vae: .\n  text_encoders: |\n    clip\n"
            "    encoders\n  custom_nodes: evil\n  is_default: true\n", encoding="utf-8")
        before = self.roots.path.read_bytes()
        details = model_locations.layout(self.roots, [self.src])
        self.assertEqual(details["detected"], [str(self.pipe)])
        self.assertEqual(len(details["external"]), 3)
        self.assertFalse(any(r["ref"] for r in details["external"]))
        self.assertEqual(self._base()["missing"], ["vae"])
        self.assertEqual(self.roots.path.read_bytes(), before)
        with self.assertRaises(Problem):
            model_locations.authorize(self.roots, [self.src], [str(self.temp)])
        with self.assertRaises(Problem):
            model_locations.authorize(self.roots, [self.src], [str(remote)])
        with patch.object(self.roots, "choose", return_value="no"):
            self.assertFalse(model_locations.authorize(self.roots, [self.src], [str(remote)])["refs"])
        self.assertEqual(self.roots.path.read_bytes(), before)
        with patch.object(self.roots, "choose", return_value="yes"):
            allowed = model_locations.authorize(self.roots, [self.src], [str(remote)])["refs"]
        row = self._base(*allowed)
        self.assertTrue(row["proof"])
        self.assertTrue(row["shared"])
        self.assertIn("model.vae", row["params"])
        created = model_scan.save(self.lib, [row])["items"][0]
        self.assertTrue(created["created"])
        again = model_scan.save(self.lib, [row])["items"][0]
        self.assertEqual(again["id"], created["id"])
        self.assertFalse(again["created"])
        self.assertEqual(self.lib.store.active_count(), 0)
        self.assertFalse(self.lib.read(created["id"])["issues"])

    def test_malicious_config_never_runs_or_implicitly_authorizes(self):
        yaml = self.app / "extra_model_paths.yaml"
        for text in ["bad: !!python/object:os.system 'bad'", "alias: &a [*a]", "x: " + "a"*131073]:
            yaml.write_text(text)
            data = model_locations.layout(self.roots, [self.src])
            self.assertTrue(data["warnings"])
            self.assertEqual(data["external"], [])
        yaml.write_text("remote:\n  vae: //remote/share\n  clip: $PRIVATE_TOKEN\n")
        self.assertFalse(model_locations.layout(self.roots, [self.src])["external"])
        with self.assertRaises(Problem):
            model_scan.scan(self.roots, [self.roots.add("data", self.disk)])
        with self.assertRaises(Problem):
            model_scan.scan(self.roots, [self.src + "/../new"])
        self.assertEqual(model_locations.layout(self.roots, [self.src + "/ComfyUI/models"])["external"], [])

    def test_portable_with_unrelated_outer_models_and_missing_previously_granted_path(self):
        (self.bundle / "models").mkdir()
        (self.app / "extra_model_paths.yaml").write_text(
            "local:\n  base_path: models\n  vae: vae\n  clip: missing\n", encoding="utf-8")
        layout = model_locations.layout(self.roots, [self.src])
        self.assertEqual(layout["detected"], [str(self.pipe)])
        self.assertEqual([item["unavailable"] for item in layout["external"]], [False, True])
        self.assertTrue(self._base()["proof"])

    def test_independently_granted_component_directories(self):
        scoped = Roots(self.temp / "separate")
        refs = [scoped.add("models", self.pipe / k)
                for k in ("vae", "transformer", "tokenizer", "text_encoder")]
        rows = model_scan.scan(scoped, refs)["models"]
        row = next(x for x in rows if x["id"] == "moss_image_base")
        self.assertTrue(row.get("proof"), row)
        self.assertTrue(model_scan.verify(scoped, row["params"])["proof"])
        with self.assertRaises(Problem):
            scoped.reference(self.pipe, ("models",))

    def test_renamed_weight_is_recognized_and_ambiguous_variant_is_flagged(self):
        loose = self.disk / "自定义名称.safetensors"
        (self.pipe / "transformer/model.safetensors").rename(loose)
        (self.disk / "无关.safetensors").write_bytes(b"bad header")
        rows = model_scan.scan(self.roots, [self.src, self.folder])["models"]
        ready = [item for item in rows if item.get("proof")]
        self.assertEqual({item["id"] for item in ready}, {"moss_image_base", "moss_image_sft"})
        for item in ready:
            self.assertTrue(item["shared"])
            self.assertIn(str(loose), item["parts"][0]["files"])
            self.assertTrue(model_scan.verify(self.roots, item["params"])["proof"])
        self.assertIn("自定义名称", model_scan.save(self.lib, ready[:1])["items"][0]["name"])

    def test_distinct_pipelines_with_the_same_internal_filenames(self):
        folders = [self.disk / "原片", self.disk / "修改版"]
        for folder in folders:
            shutil.copytree(self.pipe, folder)
        rows = model_scan.scan(self.roots, [self.folder])["models"]
        models = [row for row in rows if row["id"] == "moss_image_base" and row.get("proof")]
        self.assertEqual(len(models), 2)
        names = [item["name"] for item in model_scan.save(self.lib, models)["items"]]
        self.assertEqual({name.rsplit(" · ", 1)[-1] for name in names}, {f.name for f in folders})

    def test_installer_and_library_do_not_confuse_missing_parts(self):
        found = onboarding.scan(str(self.bundle))["models"]
        self.assertTrue(found[0]["proof"])
        (self.pipe / "tokenizer").rename(self.disk / "tokenizer")
        found = model_scan.scan(self.roots, [self.src])["models"]
        self.assertEqual(found[0]["missing"], ["tokenizer"])
        for name in ("anima", "krea2"):
            row = next(item for item in found if item["id"] == name)
            self.assertIn("transformer", row["missing"])
            self.assertNotIn("model.transformer", row["params"])
        self.assertTrue(self._base(self.folder)["proof"])

    def test_previews_recheck_files_before_writing(self):
        row = self._base()
        file = self.pipe / "transformer/model.safetensors"
        os.utime(file, (1000, 2000))
        with self.assertRaises(Problem):
            model_scan.save(self.lib, [row])
        file.write_bytes(b"invalid")
        with self.assertRaises(Problem):
            model_scan.save(self.lib, [row])
        self.assertEqual(self.lib.listing("model")["total"], 0)

    def test_two_lost_grants_atomic_repair_preserves_files_and_workflows(self):
        other = self.temp / "配件"
        other.mkdir()
        (self.pipe / "vae").rename(other / "vae")
        ref = self.roots.add("models", other)
        row = self._base(ref)
        model = model_scan.save(self.lib, [row])["items"][0]["id"]
        workflow = self._workflow(row["params"])
        path = self.lib.workflows.locate(workflow)
        original = path.read_bytes()
        original_config = self.roots.path.read_bytes()
        for p in (self.bundle, other):
            p.rename(self.disk / p.name)
        issues = model_repair.missing(self.lib, self.folder)["items"]
        self.assertEqual(len(issues), 2)
        self.assertTrue(all(issue["workflows"] == ["练习"] for issue in issues))
        changes = {v["source"]: v["suggested"] for v in issues}
        preview = model_repair.preview(self.lib, changes)
        with self.assertRaises(ValueError):
            model_repair.apply(self.lib, {**changes, self.src: self.folder}, preview["proof"])
        with patch.object(self.lib.store, "active_count", return_value=1), self.assertRaises(Problem):
            model_repair.apply(self.lib, changes, preview["proof"])
        with self.assertRaises(Problem):
            model_repair.apply(self.lib, changes, "stale")
        self.assertEqual(original_config, self.roots.path.read_bytes())
        self.assertEqual(model_repair.apply(self.lib, changes, preview["proof"])["count"], 2)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(self.lib.read(model)["issues"])
        loaded = Roots(self.home, existing=True)
        self.assertTrue(model_scan.verify(loaded, row["params"])["proof"])
        self.assertFalse(model_repair.missing(self.lib)["items"])
        self.assertEqual(self.lib.read(workflow)["revision"], 1)

    def test_missing_file_relocation_is_exact_and_survives_restart(self):
        row = self._base()
        params = row["params"]
        selected = params["model.vae"]
        model_scan.save(self.lib, [row])
        (self.pipe / "vae/model.safetensors").rename(self.disk / "new.safetensors")
        items = model_repair.missing(self.lib)["items"]
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0]["file"])
        moves = {selected: self.folder + "/new.safetensors"}
        with self.assertRaises(ValueError):
            model_repair.preview(self.lib, {selected: self.folder})
        review = model_repair.preview(self.lib, moves)
        model_repair.apply(self.lib, moves, review["proof"])
        loaded = Roots(self.home, existing=True)
        self.assertEqual(loaded.resolve(selected, ("models",)), self.disk / "new.safetensors")
        self.assertEqual(loaded.resolve(self.src, ("models",)), self.bundle)
        self.assertEqual(model_config(loaded, params)["model"]["vae"], str(self.disk / "new.safetensors"))
        self.assertFalse(model_repair.missing(self.lib)["items"])
        with self.assertRaises(Problem):
            loaded.resolve(selected, ("data",))
        self.assertTrue(json.loads(loaded.path.read_bytes())[self.src[1:]]["relocated"])

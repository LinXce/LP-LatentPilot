import copy
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.library_content import reference
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.home = self.folder / "service"
        self.model = self.folder / "本地权重"
        self.images = self.folder / "数据"
        self.images.mkdir()
        self.model.mkdir()
        self.roots = Roots(self.home)
        self.m = self.roots.add("models", self.model)
        self.d = self.roots.add("data", self.images)
        self.service = Library(Store(self.home), self.roots)
        self.data = {"kind": "dataset", "name": "集合 A", "payload": {"data.directory": self.d}}
        self.paths = {"kind": "model", "name": "集合 A", "payload": {
            "components.base_model": "anima", "model.root": self.m}}
        self.flow = {"kind": "workflow", "name": "练习", "payload": {
            "id": "x", "revision": 1, "name": "old", "target": "", "format": 1, "edges": [], "nodes": [
                {"id": "a", "kind": "future", "version": 8, "params": {}, "x": 0, "y": 1},
            ]}}
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def test_shared_resource_contract(self):
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())
        for directory in (self.model / "local" / "parts", self.model / "spare",
                          self.images / "train", self.images / "validation"):
            directory.mkdir(parents=True)
        for sample in contract["library_sets"]:
            with self.subTest(kind=sample["kind"]):
                text = json.dumps(sample).replace("@models_pipeline", self.m + "/local")
                text = text.replace("@models_empty", self.m + "/spare").replace("@data_synthetic", self.d)
                request = json.loads(text)
                saved = self.service.save(request)
                item = self.service.read(saved["id"])
                group = request["collection"]
                self.assertEqual(item["issues"], [])
                self.assertEqual(item["collection"], group)
                self.assertEqual(item["payload"], group["entries"][group["primary"]]["params"])
                self.assertEqual(item["info"]["paths"], 3 if sample["kind"] == "model" else 2)
                self.assertEqual(item["info"]["primary_name"], group["entries"][group["primary"]]["name"])

    def test_names_are_unique_by_category_revision_protects_stale_clients(self):
        model = self.service.save(self.paths)
        data = self.service.save(self.data)
        self.assertEqual(model["revision"], 1)
        self.assertNotIn("payload", data)
        with self.assertRaises(Problem) as issue:
            self.service.save({**self.paths, "name": " 集合 ａ "})
        self.assertEqual(issue.exception.status, 409)
        update = self.service.save({**self.paths, **model, "name": "update"})
        self.assertEqual(update["revision"], 2)
        for action in (self.service.save, self.service.remove):
            with self.assertRaises(Problem) as issue:
                action({**self.paths, **model})
            self.assertEqual(issue.exception.status, 409)
        with self.assertRaises(Problem):
            self.service.save({**update, **self.data})
        for key in ("id", "revision"):
            with self.assertRaises(Problem):
                self.service.save({**self.data, key: data[key]})
        self.assertEqual(len(self.service.listing("model", "UP")["items"]), 1)
        self.assertEqual(self.service.listing("dataset")["items"], [data])
        self.service.remove(update)
        self.assertTrue(self.model.is_dir())
        self.assertTrue(self.roots.resolve(self.m, ["models"]).exists())
        self.assertEqual(self.service.listing("model")["total"], 0)

    def test_racing_updates_only_one_wins(self):
        first = self.service.save(self.data)

        def save(i):
            try:
                return self.service.save({**first, **self.data, "name": f"改动 {i}"})["revision"]
            except Problem as exc:
                return exc.status

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sorted(pool.map(save, range(4))), [2, 409, 409, 409])
        self.assertEqual(self.service.listing("dataset")["total"], 1)

    def test_pagination_and_stale_roots_are_not_silently_rebound(self):
        for i in range(56):
            record = self.service.save({**self.data, "name": f"图库 {i}"})
        self.assertEqual(self.service.listing("dataset")["items"][0], record)
        self.assertEqual(len(self.service.listing("dataset", offset=50)["items"]), 6)
        self.assertEqual(self.service.listing("dataset", "%")["total"], 0)
        self.images.rename(self.folder / "移动")
        reopened = Library(Store(self.home), Roots(self.home))
        entry = reopened.read(record["id"])
        self.assertEqual(entry["issues"][0]["field"], "data.directory")
        self.assertEqual(entry["payload"], self.data["payload"])
        new = reopened.roots.add("data", self.folder / "移动")
        reopened.save({**entry, "payload": {"data.directory": new}})
        self.assertFalse(reopened.read(record["id"])["issues"])

    def test_role_missing_paths_different_types_and_no_auto_grant(self):
        before = self.roots.describe()
        (self.model / "ok.safetensors").write_bytes(b"test")
        (self.model / "other.bin").write_bytes(b"test")
        weight = self.m + "/ok.safetensors"
        self.assertEqual(reference(self.roots, "model.vae", str(self.model / "ok.safetensors")), weight)
        for path in (str(self.folder), "", str(self.images), str(self.model / "missing"), "other"):
            with self.assertRaises(ValueError):
                reference(self.roots, "model.root", path)
        for params in [
            {"model.vae": self.d}, {"model.tokenizer": weight}, {"model.search_dirs": [weight]},
            {"model.search_dirs": [self.m, self.m]}, {"model.vae": self.m + "/other.bin"},
            {"model.offline": False}, {"model.vae": self.m + "/../旧文件"},
            {"model.root": str(self.model)}, {"model.vae": self.m + "/disappeared"},
            {"components.base_model": "missing"}, {"model.search_dirs": [None]},
        ]:
            with self.subTest(params=params), self.assertRaises(Problem):
                self.service.save({**self.paths, "payload": {**self.paths["payload"], **params}})
        self.assertEqual(self.roots.describe(), before)
        self.assertEqual(self.service.listing("model")["total"], 0)
        for base in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            candidate = {"model.transformer": weight, "model.search_dirs": [self.m], "components.base_model": base}
            row = self.service.save({**self.paths, "name": base, "payload": candidate})
            self.assertEqual(row["info"], {"base_model": base, "paths": 2})

    def test_count_checks_caption_pairs_without_decoding_or_hashing_images(self):
        (self.images / "a.png").write_bytes(b"dummy")
        with self.assertRaisesRegex(Problem, "缺少同名"):
            self.service.inspect(self.data)
        (self.images / "a.txt").write_text("caption", encoding="utf8")
        child = self.images / "folder"
        child.mkdir()
        (child / "b.webp").write_bytes(b"dummy")
        self.assertEqual(self.service.inspect(self.data)["images"], 1)
        subset = {"data.directory": self.d, "data.caption_format": "fixed", "data.fixed_caption": "test",
                  "data.recursive": True, "data.validation_only": True}
        self.assertEqual(self.service.inspect({"kind": "dataset", "payload": subset})["images"], 2)
        for bad in [
            {"data.caption_format": "fixed"}, {"data.caption_format": "layout_json", "data.flip": True},
            {"data.directory": self.m}, {"data.directory": "missing"}, {"data.repeats": 0},
            {"data.resolution": 768}, {"data.weight": 0.}, {"data.fixed_caption": "oops"},
        ]:
            with self.assertRaises(Problem):
                self.service.save({**self.data, "payload": {**self.data["payload"], **bad}})
        self.assertTrue(self.service.save({**self.data, "payload": subset})["info"]["validation_only"])
        self.assertTrue(self.service.inspect(self.paths)["missing"])
        self.assertEqual(list(self.model.iterdir()), [])

    def test_model_groups_keep_a_flat_default_and_legacy_edits_cannot_discard_siblings(self):
        backup = self.model / "SSD"
        backup.mkdir()
        original = self.service.save(self.paths)
        primary = self.paths["payload"]
        alternate = {**primary, "model.root": self.m + "/SSD", "model.search_dirs": [self.m]}
        group = {"primary": 1, "note": "Cold cache\n明天复测", "entries": [
            {"name": "工作站", "params": primary}, {"name": "移动 SSD", "params": alternate},
        ]}
        saved = self.service.save({**original, "collection": group})
        self.assertEqual(saved["info"]["groups"], 2)
        self.assertEqual(saved["info"]["paths"], 3)
        for q in ("移动 ｓｓｄ", "工作站", "ANIMA", "cache"):
            self.assertEqual(self.service.listing("model", q)["items"], [saved])
        self.assertNotIn("_keywords", saved["info"])
        self.assertNotIn("collection", saved)
        item = Library(Store(self.home), Roots(self.home)).read(saved["id"])
        self.assertEqual(item["payload"], alternate)
        self.assertEqual(item["collection"], group)
        self.assertEqual(item["issues"], [])
        with self.assertRaises(Problem) as error:
            self.service.save({**saved, "payload": primary})
        self.assertEqual(error.exception.status, 409)
        with self.assertRaises(Problem):
            self.service.save({**saved, "payload": primary, "collection": group})
        backup.rename(self.model / "offline")
        item = self.service.read(saved["id"])
        self.assertEqual([issue["index"] for issue in item["issues"]], [1])
        self.assertEqual(item["collection"]["entries"][0]["params"], primary)
        fixed = self.service.save({**saved, "collection": {"primary": 0, "entries": group["entries"][:1]}})
        self.assertEqual(self.service.read(fixed["id"])["issues"], [])
        self.assertEqual(self.service.listing("model", "cache")["total"], 0)
        self.assertTrue((self.model / "offline").is_dir())

    def test_group_boundaries_and_reject_unauthorized_duplicate_or_mixed_model(self):
        opts = {"name": "主路径", "params": self.paths["payload"]}
        folder = self.model / "models"
        folder.mkdir()
        ref = self.roots.add("models", folder)
        spare = {"name": "分件", "params": {**opts["params"], "model.root": self.m + "/models"}}
        group = {"primary": 0, "entries": [opts, spare]}
        for change in [
            {"primary": True}, {"primary": -1}, {"primary": 2}, {"primary": "1"},
            {"entries": []}, {"entries": [None]}, {"note": "a" * 2049}, {"unknown": 42},
            {"entries": [opts, {**spare, "name": " 主路径 "}]},
            {"entries": [opts, {**opts, "name": "重复"}]},
            {"entries": [spare, {**opts, "params": {**opts["params"], "model.root": ref}}]},
            *({"entries": [opts, {**spare, "params": {**spare["params"], **extra}}]} for extra in [
                {"model.root": self.d}, {"model.root": self.m + "/../models"},
                {"model.offline": True}, {"components.base_model": "krea2"},
                {"model.vae": "D:/not-granted"}, {"model.search_dirs": [self.m, self.m]},
            ]),
        ]:
            with self.subTest(change=change), self.assertRaises(Problem):
                self.service.save({"kind": "model", "name": "主机", "collection": {**group, **change}})
        with self.assertRaises(Problem):
            self.service.save({**self.flow, "collection": group})
        self.assertEqual(self.service.listing("model")["total"], 0)

    def test_dataset_groups_select_distinct_subsets_with_independent_settings(self):
        (self.images / "holdout").mkdir()
        a = {"name": "训练", "params": {**self.data["payload"], "data.repeats": 3}}
        b = {"name": "验证", "params": {"data.directory": self.d + "/holdout",
             "data.validation_only": True, "data.caption_format": "fixed", "data.fixed_caption": "ok"}}
        body = {"kind": "dataset", "name": "子集组"}
        parent = {"name": "递归", "params": {**a["params"], "data.recursive": True}}
        for entries in ([parent, b], [b, parent], [a, {**a, "name": "相同路径"}],
                        [a, {**b, "params": {**b["params"], "data.repeats": 0}}]):
            with self.assertRaises(Problem):
                self.service.save({**body, "collection": {"primary": 1, "entries": entries}})
        saved = self.service.save({**body, "collection": {"primary": 0, "entries": [a, b]}})
        self.assertEqual(saved["info"]["validation_count"], 1)
        item = self.service.read(saved["id"])
        self.assertEqual(item["payload"], a["params"])
        self.assertEqual(item["collection"]["entries"], [a, b])
        self.assertEqual(item["issues"], [])
        row = self.service.save({**saved, "collection": {"primary": 0, "entries": [b, a]}})
        with self.assertRaises(Problem) as error:
            self.service.save(item)
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.service.read(row["id"])["payload"], b["params"])

    def test_draft_storage_is_inert_and_persistent(self):
        original = copy.deepcopy(self.flow)
        row = self.service.save(self.flow)
        self.assertEqual(original, self.flow)
        saved = Library(Store(self.home), Roots(self.home)).read(row["id"])
        self.assertEqual(saved["payload"], {**self.flow["payload"], "name": "练习"})
        for patch_ in [{"nodes": [None]}, {"format": 0}, {"revision": True}, {"edges": [{}]},
                       {"edges": [{"source": "a", "target": "b", "port": "data", "out": "data"}]}]:
            with self.assertRaises(Problem):
                self.service.save({**self.flow, "name": "无效", "payload": {**self.flow["payload"], **patch_}})
        with self.service.store.connection() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 0)

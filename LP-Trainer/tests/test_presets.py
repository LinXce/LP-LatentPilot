import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class Presets(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        self.lib = self.restart()
        self.preset = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["preset"]

    def restart(self):
        return Library(Store(self.home), Roots(self.home))

    def test_presets_are_independent_reusable_and_versioned(self):
        saved = self.lib.save(self.preset)
        self.assertEqual(saved["info"]["node_kind"], "bundle")
        self.assertEqual(saved["info"]["parameters"], 4)
        key = saved["id"]
        self.assertEqual(self.restart().read(key)["payload"], self.preset["payload"])
        self.assertEqual(self.lib.listing("preset", "预热", node_kind="bundle")["total"], 1)
        self.assertEqual(self.lib.listing("preset", node_kind="optimizer")["total"], 0)
        self.assertEqual(self.lib.listing("workflow")["total"], 0)
        with self.assertRaisesRegex(Problem, "同名"):
            self.lib.save(self.preset)
        newer = self.lib.save({**self.preset, "id": key, "revision": 1})
        with self.assertRaises(Problem):
            self.lib.remove(saved)
        self.lib.remove(newer)
        self.assertEqual(self.restart().listing("preset")["total"], 0)

    def test_draft_validation_and_no_links_to_local_state(self):
        payload = self.preset["payload"]
        for patch in ({"target": "optimizer"}, {"from_run": "run"}, {"nodes": []},
                      {"edges": [{**payload["edges"][0], "port": "bad"}]}):
            with self.subTest(patch=patch), self.assertRaises(Problem):
                self.lib.save({**self.preset, "payload": {**payload, **patch}})
        for patch in ({"origin": {}}, {"inactive": {}}, {"drafts": {}}, {"group": "other"},
                      {"bundle": {"fields": "xyz"}}, {"version": 87}, {"params": {"runtime.device": "cpu"}},
                      {"params": {"training.learning_rate": {"invalid": 1}}}):
            bad = copy.deepcopy(self.preset)
            bad["payload"]["nodes"][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(Problem):
                self.lib.save(bad)
        self.assertEqual(self.lib.listing("preset")["total"], 0)

    def test_prompt_search_includes_text_only_for_scoped_queries(self):
        params = {"sample.prompts": ["暖光", {"prompt": "Soft light", "width": 768, "height": 1024}],
                  "sample.negative_prompt": "ＷＡＴＥＲＭＡＲＫ", "sample.seed": 12345}
        node = {"kind": "prompts", "id": "p", "version": 1, "x": 0, "y": 0, "params": params}
        payload = {**self.preset["payload"], "nodes": [node], "edges": []}
        saved = self.lib.save({"kind": "preset", "name": "夜景", "payload": payload})
        result = self.lib.listing("preset", "夜景 暖光 SOFT watermark", node_kind="prompts")
        self.assertEqual([item["id"] for item in result["items"]], [saved["id"]])
        self.assertNotIn("payload", result["items"][0])
        self.assertEqual(self.lib.listing("preset", "watermark")["total"], 0)
        for term in ("12345", "width", "soft rainy"):
            self.assertEqual(self.lib.listing("preset", term, node_kind="prompts")["total"], 0)

    def test_prompt_match_once_with_focus_and_filter_before_paging(self):
        from lp_service.presets import prompt_filter

        query = "预设 SOFT"
        opts = dict(kind="preset", q=query, node_kind="prompts", sort="name")
        node = {"kind": "prompts", "id": "p", "version": 1, "x": 0, "y": 0,
                "params": {"sample.prompts": ["soft light"]}}
        payload = {**self.preset["payload"], "nodes": [node], "edges": []}
        self.lib.save(self.preset)
        for i in range(54):
            selected = self.lib.save({"kind": "preset", "name": f"预设 {i}", "payload": payload})
        node["params"] = {"sample.prompts": ["morning"]}
        other = self.lib.save({"kind": "preset", "name": "预设 54", "payload": payload})
        # All these names match. SQLite can decide without passing any prompt
        # payload to Python, even when the current selection is on page two.
        by_name = mock.Mock(wraps=prompt_filter("预设"))
        with mock.patch("lp_service.library.prompt_filter", return_value=by_name):
            named = self.lib.listing(**{**opts, "q": "预设"}, focus=other["id"])
        self.assertEqual((named["total"], named["offset"]), (55, 50))
        by_name.assert_not_called()
        match = mock.Mock(wraps=prompt_filter(query))
        with mock.patch("lp_service.library.prompt_filter", return_value=match):
            last = self.lib.listing(**opts, focus=selected["id"])
        self.assertEqual(match.call_count, 55)
        self.assertEqual((last["total"], last["offset"]), (54, 50))
        self.assertEqual([x["name"] for x in last["items"]], [f"预设 {i}" for i in range(50, 54)])
        self.assertEqual(self.lib.listing(**opts, offset=50, focus=other["id"]), last)
        first = self.lib.listing(**opts, offset=50, focus=selected["id"], direction="desc")
        self.assertEqual((first["offset"], first["items"][0]["id"]), (0, selected["id"]))
        self.assertEqual(self.lib.listing(**opts, offset=100)["items"], [])
        self.assertEqual(self.lib.listing(**{**opts, "q": "missing"})["total"], 0)

    def test_single_node_excludes_paths_and_keeps_prompt_rows(self):
        payload = self.preset["payload"]
        node = {"kind": "prompts", "id": "p", "version": 1, "x": 0, "y": 0,
                "params": {"sample.prompts": [{"prompt": "猫", "width": 768, "height": 1024}]}}
        item = {**self.preset, "payload": {**payload, "nodes": [node], "edges": []}}
        self.assertEqual(self.lib.save(item)["info"]["node_kind"], "prompts")
        item["name"] = "其他"
        for kind, key in (("model", "model.search_dirs"), ("model", "model.root"),
                          ("weights", "resume.weights"), ("state", "training.extra_steps"),
                          ("subset", "data.directory"), ("output", "output.directory")):
            node.update(kind=kind, params={key: "@local"})
            with self.subTest(key=key), self.assertRaises(Problem):
                self.lib.save(item)

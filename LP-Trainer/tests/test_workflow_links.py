"""Moving one flow between independent installations must not move filesystem grants."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.resources import Roots
    from lp_service.store import Store
    from lp_service.workflow_links import links
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class WorkflowLinks(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.a, self.b = (self.machine(root / name) for name in ("旧机器", "new"))
        self.paths = {"data.directory": self.a.d + "/train", "data.mask_directory": self.a.d + "/mask"}

    def machine(self, root):
        for part in ("private-pipeline", "private-pipeline/备用", "data/train", "data/mask", "data/left", "data/right"):
            (root / part).mkdir(parents=True)
        roots = Roots(root / "service")
        library = Library(Store(roots.home), roots)
        library.d = roots.add("data", root / "data")
        library.m = roots.add("models", root / "private-pipeline")
        library.local = root
        def entry(name, **params):
            return {"name": name, "params": params}
        library.save(dict(kind="model", name="底模", collection=dict(primary=0, entries=[
            entry("常用 / 分片", **{"components.base_model": "anima", "model.root": library.m,
                                "model.search_dirs": [library.m + "/备用"]}),
        ])))
        library.save(dict(kind="dataset", name="素材", payload={"data.directory": library.d + "/train",
                                                             "data.mask_directory": library.d + "/mask"}))
        library.save(dict(kind="dataset", name="冷暖", collection=dict(primary=0, paired=True, entries=[
            entry("冷", **{"data.directory": library.d + "/left", "data.recursive": True}),
            entry("暖", **{"data.directory": library.d + "/right", "data.recursive": True}),
        ])))
        return library

    def request(self, machine, action, *items):
        return links(machine.store, machine.roots, dict(action=action, entries=list(items)))["entries"]

    def test_repeated_paths_are_bounded_before_response_encoding(self):
        spec = dict(kind="dataset", token="@dataset/素材", fields=["data.directory"])
        with patch("lp_service.workflow_links.MAX_RESPONSE", 1024):
            self.assertEqual(self.request(self.a, "resolve", spec)[0]["data.directory"], self.a.d + "/train")
            with self.assertRaisesRegex(Problem, "大小限制"):
                self.request(self.a, "resolve", *([spec] * 100))

    def test_two_homes_grouped_model_optional_mask_polarity_and_output(self):
        model = {"model.root": self.a.m, "model.search_dirs": [self.a.m + "/备用"]}
        pair = {"data.slider_positive_dir": self.a.d + "/left", "data.slider_negative_dir": self.a.d + "/right"}
        spec = [dict(kind="model", values=model, base="anima"), dict(kind="dataset", values=self.paths),
                dict(kind="dataset", values={"data.directory": self.a.d + "/train"}), dict(kind="pair", values=pair)]
        tokens = self.request(self.a, "identify", *spec)
        self.assertEqual(tokens, ["@model/anima/底模/常用 %2F 分片", "@dataset/素材", "@dataset/素材", "@pair/冷暖/reverse"])
        for secret in ("private-pipeline", "@data_", "@models_", "train", "left", "right"):
            self.assertNotIn(secret, str(tokens))
        req = [{**s, "fields": list(s["values"]), "token": t} for s, t in zip(spec, tokens, strict=True)]
        for item in req:
            del item["values"]
        req.append(dict(kind="output", token="@output/default", fields=["output.parent"]))
        grants = self.b.roots.path.read_bytes()
        got = self.request(self.b, "resolve", *req)
        self.assertEqual(got[0], {"model.root": self.b.m, "model.search_dirs": [self.b.m + "/备用"]})
        self.assertEqual(got[1], {"data.directory": self.b.d + "/train", "data.mask_directory": self.b.d + "/mask"})
        self.assertEqual(got[2], {"data.directory": self.b.d + "/train"})
        self.assertEqual(got[3], {"data.slider_positive_dir": self.b.d + "/left",
                                  "data.slider_negative_dir": self.b.d + "/right"})
        self.assertEqual(self.b.roots.resolve(got[4]["output.parent"], ("output",)), self.b.roots.data / "output")
        self.assertEqual(grants, self.b.roots.path.read_bytes())
        self.assertNotIn(self.a.m, str(got))
        self.assertEqual(self.request(self.b, "resolve", req[0] | dict(base="krea2"),
                                      req[0] | dict(fields=["model.root"])), [None, None])
        (self.b.local / "data/mask").rmdir()
        (self.b.local / "data/left").rmdir()
        (self.b.local / "private-pipeline/备用").rmdir()
        self.assertEqual(self.request(self.b, "resolve", *req[:4]), [None, None, got[2], None])

    def test_ambiguous_references_and_local_names_never_leak(self):
        item = dict(kind="dataset", values=self.paths)
        self.a.save(dict(kind="dataset", name="另一种", payload=self.paths))
        self.assertEqual(self.request(self.a, "identify", item), [None])
        for i, name in enumerate((r"D:\user\data", "/srv/secret", "file:///data", "@data_000/folder")):
            (self.a.local / "data" / str(i)).mkdir()
            values = {"data.directory": self.a.d + "/" + str(i)}
            self.a.save(dict(kind="dataset", name=name, payload=values))
            self.assertEqual(self.request(self.a, "identify", dict(kind="dataset", values=values)), [None])

    def test_malformed_or_wrong_usage_has_no_fallback(self):
        req = dict(kind="dataset", token="@dataset/../../data", fields=["data.directory"])
        self.assertEqual(self.request(self.b, "resolve", req), [None])
        for item in (req | dict(fields=["model.root"]), req | dict(fields=[{}]),
                     req | dict(token="@output/default"), req | dict(kind=[]), req | dict(path=".")):
            with self.assertRaises(Problem):
                self.request(self.b, "resolve", item)
        for value in ("C:/users", None, ["@"], {}, ""):
            with self.assertRaises(Problem):
                self.request(self.a, "identify", dict(kind="dataset", values={"data.directory": value}))

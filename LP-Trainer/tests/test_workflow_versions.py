"""Manual drafts must not publish a new file or replace a stale page."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service import workflow_versions
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class WorkflowVersions(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.store = Store(root)
        self.library = Library(self.store, Roots(root))
        self.flow = dict(id="graph", name="小猫", revision=1, format=1, target="", edges=[], nodes=[
            dict(id="a", kind="model", x=0, y=0, params={"model.root": "@missing"}, version=1),
        ])
        self.row = self.library.save(dict(kind="workflow", name="小猫", payload=self.flow))
        self.key = self.row["id"]

    def save(self, note="训练前", revision=1, **change):
        return workflow_versions.save(self.library, self.key, revision, dict(payload=self.flow | change, note=note))

    def test_dirty_version_does_not_mutate_the_library_and_survives_renaming(self):
        path = self.library.workflows.locate(self.key)
        old = path.read_bytes()
        self.assertEqual(self.save(edges=[], nodes=[])["number"], 1)
        self.assertTrue(self.save(nodes=[])["unchanged"])
        self.assertEqual(old, path.read_bytes())
        self.assertEqual(self.library.read(self.key)["revision"], 1)
        self.library.save(dict(kind="workflow", name="已改名", id=self.key, revision=1, payload=self.flow))
        with self.assertRaises(Problem) as cm:
            self.save()
        self.assertEqual(cm.exception.status, 409)
        self.assertEqual(self.save("另一个版本", revision=2)["number"], 2)
        self.library = Library(self.store, Roots(self.store.home))
        history = workflow_versions.versions(self.store, self.key)
        self.assertEqual([v["name"] for v in history["items"]], ["已改名", "小猫"])
        self.assertEqual(workflow_versions.versions(self.store, self.key, 1)["payload"]["nodes"], [])
        self.assertEqual(workflow_versions.versions(self.store, self.key, 2)["payload"]["nodes"], self.flow["nodes"])
        with patch.object(self.library.workflows, "remove", side_effect=OSError):
            with self.assertRaises(OSError):
                self.library.remove(dict(id=self.key, revision=2))
        self.assertEqual(workflow_versions.versions(self.store, self.key), history)
        self.library.remove(dict(id=self.key, revision=2))
        with self.store.connection() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM workflow_versions").fetchone()[0], 0)

    def test_paging_and_conflicts(self):
        for i in range(53):
            self.save(str(i))
        page = workflow_versions.versions(self.store, self.key)
        self.assertTrue(page["more"])
        self.assertNotIn("payload", page["items"][0])
        tail = workflow_versions.versions(self.store, self.key, before=page["items"][-1]["number"])
        self.assertFalse(tail["more"])
        self.assertEqual([v["number"] for v in tail["items"]], [3, 2, 1])
        with self.assertRaises(Problem):
            workflow_versions.versions(self.store, self.key, 54)
        for invalid in (dict(note="x" * 241), dict(note=[]), dict(id="other"), dict(nodes=[None]),
                        dict(format=2), dict(extra="a" * 2**21)):
            with self.subTest(invalid=next(iter(invalid))), self.assertRaises(Problem):
                self.save(**invalid)
        self.assertEqual(workflow_versions.versions(self.store, self.key), page)

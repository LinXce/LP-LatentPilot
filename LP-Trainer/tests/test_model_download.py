"""Pinned downloads against small in-memory HTTP responses, never user files or public endpoints."""

import hashlib
import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_trainer.files import UserError
from lp_trainer.models import hubs

try:
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.model_download import Downloads, prepare
    from lp_service.model_packages import File, Package, catalog, choices
    from lp_service.model_scan import verify
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class Response(io.BytesIO):
    def __init__(self, data, start=None):
        super().__init__(data[start or 0:])
        self.status = 200 if start is None else 206
        self.headers = {} if start is None else {"Content-Range": f"bytes {start}-{len(data)-1}/{len(data)}"}


def artifact(name, data):
    return File("test/weights", "immutable", name, name,
                {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()})


class Hub(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data = b"verified and resumable"
        self.file = artifact("file.bin", self.data)
        self.path = self.folder / "file.bin"
        self.partial = self.folder / "file.bin.part"
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def test_probe_checks_ranges_and_tolerates_chunked(self):
        with patch.object(hubs, "urlopen", return_value=Response(self.data)):
            self.assertGreater(hubs._probe(self.file, "ms")["rate"], 0)
        for response in (Response(self.data, 3), Response(self.data[:4])):
            with patch.object(hubs, "urlopen", return_value=response):
                self.assertEqual(hubs._probe(self.file, "ms")["rate"], 0)
        def probe(file, source):
            return dict(source=source, rate={"hf": 1, "mirror": 0, "ms": 3}[source])
        with patch.object(hubs, "_probe", probe):
            self.assertEqual([r["source"] for r in hubs.rank(self.file)], ["ms", "hf", "mirror"])

    def test_retry_falls_back_and_resumes_same_pinned_content(self):
        self.partial.write_bytes(self.data[:4])
        with patch("lp_trainer.models.transfer.urlopen", side_effect=[TimeoutError(), Response(self.data, 4)]) as get:
            hubs.acquire(self.file, self.path, ["ms", "mirror"], lambda *_: None, lambda: None)
            first, second = [c.args[0] for c in get.call_args_list]
            self.assertIn("modelscope.cn", first.full_url)
            self.assertIn("hf-mirror.com", second.full_url)
            self.assertEqual(second.get_header("Range"), "bytes=4-")
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(self.partial.exists())

    def test_wrong_hash_or_length_never_published(self):
        with patch("lp_trainer.models.transfer.urlopen", side_effect=lambda *_a, **_kw: Response(b"x"*len(self.data))):
            with self.assertRaisesRegex(UserError, "哈希"):
                hubs.acquire(self.file, self.path, ["ms"], lambda *_: None, lambda: None)
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"not ours")
        with self.assertRaisesRegex(UserError, "已保留"):
            hubs.acquire(self.file, self.path, ["ms"], lambda *_: None, lambda: None)
        self.assertEqual(self.path.read_bytes(), b"not ours")

    def test_bad_http_response_preserves_resume_point(self):
        self.partial.write_bytes(self.data[:4])
        for headers in [{"Content-Type": "text/html; charset=utf-8"}, {"Content-Length": "44"}]:
            def get(*args, **kwargs):
                response = Response(b"login")
                response.headers = headers
                return response
            with patch("lp_trainer.models.transfer.urlopen", side_effect=get), self.assertRaises(UserError):
                hubs.acquire(self.file, self.path, ["ms"], lambda *_: None, lambda: None)
            self.assertFalse(self.path.exists())
            self.assertEqual(self.partial.read_bytes(), self.data[:4])

    def test_shipped_catalog(self):
        self.assertEqual({b["id"] for b in catalog()}, {"moss_image_base", "moss_image_sft", "anima", "krea2"})
        for record in catalog():
            for group in choices(record["id"]).values():
                for choice in group:
                    for file in choice.files:
                        self.assertGreater(file.size, 0)
                        self.assertEqual(len(file.spec.get("sha256", "")) or len(file.spec["git"]),
                                         64 if "sha256" in file.spec else 40)
                        self.assertEqual(len(file.revision), 40)
                        self.assertTrue(all(hubs.url(file, s).startswith("https://") for s in hubs.SOURCES))
        raw = choices("krea2")
        self.assertFalse(raw["transformer"])
        self.assertEqual(raw["text_encoder"][0].code, "fp8")
        self.assertEqual([p.code for p in choices("anima")["transformer"]], ["original"])
        base, sft = choices("moss_image_base"), choices("moss_image_sft")
        for name in ("text_encoder", "vae", "tokenizer"):
            self.assertEqual(base[name][0].key, sft[name][0].key)
        self.assertNotEqual(base["transformer"][0].key, sft["transformer"][0].key)
        self.assertIn("OpenMOSS/MOSS-Image-Base", hubs.url(base["tokenizer"][0].files[0], "ms"))


class Download(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .fixtures import tiny_pipeline

        cls.temp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        tiny_pipeline(cls.temp)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.roots = Roots(self.root / "service")
        self.lib = Library(Store(self.roots.home), self.roots)
        self.jobs = Downloads(self.lib)
        self.addCleanup(self.jobs.close)
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.args = dict(base="moss_image_base", source="auto",
                         parts=dict(transformer="int8", text_encoder="w4a8", vae="original", tokenizer="original"))

    def test_preview_precision_scope_and_limits(self):
        self.assertFalse((self.roots.home / "models").exists())
        info = prepare(self.roots, self.args).review
        self.assertFalse((self.roots.home / "models").exists())
        self.assertEqual(info["total"], info["remaining"])
        self.assertFalse(any("-of-0000" in f["path"] for f in info["files"]))
        self.assertLess(info["total"], 13 * 2**30)
        self.assertGreater(info["total"], 12 * 2**30)
        with self.assertRaises(Problem):
            prepare(self.roots, {**self.args, "folder": str(self.root)})
        for item in ({"folder": []}, {"local": {"vae": {}}}, {"local": {"bogus": ""}}):
            with self.assertRaises(Problem):
                prepare(self.roots, {**self.args, **item})
        with self.assertRaises(Problem):
            prepare(self.roots, {**self.args, "source": "https://localhost"})
        with self.assertRaises(Problem):
            prepare(self.roots, {**self.args, "base": "anima"})
        with self.assertRaises(Problem):
            self.jobs.start({**self.args, "proof": "bad"})
        with patch.dict(os.environ, HF_HUB_OFFLINE="1"), self.assertRaisesRegex(Problem, "离线"):
            self.jobs.start({**self.args, "proof": info["proof"]})

    def _fixture(self):
        files, options = {}, {}
        for name, code in self.args["parts"].items():
            built = []
            for file in (self.temp / "model" / name).iterdir():
                raw = file.read_bytes()
                spec = artifact(file.name, raw)
                spec = File(spec.repo, spec.revision, name + "/" + file.name, file.name, spec.spec)
                files[spec.remote] = raw
                built.append(spec)
            options[name] = [Package(code, "tiny", tuple(built))]
        self.enterContext(patch("lp_service.model_download.model_packages.choices", return_value=options))
        self.enterContext(patch.object(hubs, "rank", return_value=[{"source": "ms", "rate": 200}]))
        return files

    def _start(self):
        review = prepare(self.roots, self.args).review
        return self.jobs.start({**self.args, "proof": review["proof"]})

    def _result(self):
        self.jobs.worker.join(20)
        self.assertFalse(self.jobs.worker.is_alive())
        return self.jobs.progress()

    def test_real_headers_registration_and_no_redownload(self):
        from lp_service.model_scan import scan, save

        files = self._fixture()
        def get(request, **kwargs):
            self.assertIn("modelscope.cn", request.full_url)
            return Response(files[request.full_url.split("/master/")[1]])
        with patch("lp_trainer.models.transfer.urlopen", side_effect=get) as opened:
            self._start()
            result = self._result()
            self.assertEqual(result["status"], "complete", result)
            self.assertTrue(result["item"]["created"])
            item = self.lib.read(result["item"]["id"])
            self.assertTrue(verify(self.roots, item["payload"])["proof"])
            self.assertEqual(prepare(self.roots, self.args).review["remaining"], 0)
            self._start()
            self.assertFalse(self._result()["item"]["created"])
            self.assertEqual(opened.call_count, len(files))
        ref = self.roots.reference(self.roots.home / "models", ("models",))
        ready = [row for row in scan(self.roots, [ref])["models"] if "proof" in row]
        self.assertEqual([row["id"] for row in ready], ["moss_image_base"])
        self.assertFalse(save(self.lib, ready)["items"][0]["created"])
        self.assertEqual(self.lib.listing("model")["total"], 1)
        self.assertEqual(self.lib.store.active_count(), 0)

    def test_deleted_local_file_is_not_silently_downloaded(self):
        self._fixture()
        prepared = prepare(self.roots, self.args)
        for file, path, _, _ in prepared.transfers:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((self.temp / "model" / file.remote).read_bytes())
        ready = prepare(self.roots, self.args)
        self.assertEqual(ready.review["remaining"], 0)
        ready.transfers[0][1].unlink()
        with patch("lp_trainer.models.transfer.urlopen", side_effect=AssertionError("network")):
            with self.assertRaisesRegex(UserError, "预览"):
                self.jobs._transfer(ready)

    def test_double_start_pause_and_partial_download(self):
        files = self._fixture()
        self.args["parts"] = {k: v if k == "tokenizer" else "skip" for k, v in self.args["parts"].items()}
        entered, release = threading.Event(), threading.Event()
        def get(request, **kwargs):
            entered.set()
            release.wait(5)
            return Response(files[request.full_url.split("/master/")[1]])
        with patch("lp_trainer.models.transfer.urlopen", side_effect=get):
            started = self._start()
            self.assertTrue(entered.wait(3))
            with self.assertRaises(Problem):
                self._start()
            with self.assertRaises(Problem):
                self.jobs.cancel("other")
            self.jobs.cancel(started["job"])
            release.set()
            self.assertEqual(self._result()["status"], "paused")
            self._start()
            self.assertEqual(self._result()["status"], "complete")
        self.assertEqual(self.lib.listing("model")["total"], 0)
        self.assertFalse(any(r["role"] == "models" for r in self.roots.describe()))

"""The installation network can be exercised without an actual network or any training files."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

from provision import downloads, online  # noqa: E402

from lp_trainer.files import UserError  # noqa: E402
from lp_trainer.pins import pins  # noqa: E402


class Response(io.BytesIO):
    def __init__(self, data, *, content_range=None, length=None):
        super().__init__(data)
        self.status = 206 if content_range is not None else 200
        self.headers = {"Content-Length": len(data) if length is None else length, "Content-Range": content_range}


class Downloads(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.full = self.work / "lib.whl"
        self.part = self.work / "lib.whl.part"
        self.url = "https://files.pythonhosted.org/packages/lib.whl"
        self.data = b"0123456789"
        self.progress = []

    def download(self):
        return downloads.fetch(self.url, self.full, len(self.data), hashlib.sha256(self.data).hexdigest(),
                               self.progress.append)

    def test_resume_validate_and_reuse(self):
        self.part.write_bytes(b"012")
        with patch.object(downloads, "request", return_value=Response(b"3456789", content_range="bytes 3-9/10")) as req:
            self.download()
            self.download()
            req.assert_called_once_with(self.url, 3)
        self.assertEqual(self.full.read_bytes(), self.data)
        self.assertEqual(self.progress, [3, 10, 10])
        self.assertFalse(self.part.exists())

    def test_complete_response_restarts_range_and_never_duplicates(self):
        self.part.write_bytes(b"123")
        with patch.object(downloads, "request", return_value=Response(self.data)):
            self.download()
        self.assertEqual(self.full.read_bytes(), self.data)
        self.assertEqual(self.progress, [0, 10])

    def test_interruption_then_success(self):
        responses = [Response(b"012345", length=10), Response(b"6789", content_range="bytes 6-9/10")]
        with patch.object(downloads, "request", side_effect=responses), patch.object(downloads.time, "sleep"):
            self.download()
        self.assertEqual(self.full.read_bytes(), self.data)
        self.assertEqual(self.progress, [0, 6, 6, 10])

    def mirrored(self, failed, sources):
        return downloads.fetch(self.url, self.full, len(self.data), hashlib.sha256(self.data).hexdigest(),
                               self.progress.append, use_mirrors=True, failed=failed,
                               source=lambda name, offset: sources.append((name, offset)))

    def test_mirror_resume_and_full_cache_do_not_contact_official(self):
        self.part.write_bytes(self.data[:3])
        sources = []
        with patch.object(downloads, "request", return_value=Response(b"3456789", content_range="bytes 3-9/10")) as req:
            self.mirrored(set(), sources)
            self.full.rename(self.part)
            self.mirrored(set(), sources)
            self.mirrored(set(), sources)
            req.assert_called_once_with("https://pypi.tuna.tsinghua.edu.cn/packages/lib.whl", 3)
        self.assertEqual(sources, [("pypi.tuna.tsinghua.edu.cn", 3)])
        self.assertEqual(self.full.read_bytes(), self.data)

    def test_mirror_fallback_keeps_prefix_skips_failed_hosts_and_reuses_pinned_url(self):
        self.part.write_bytes(self.data[:3])
        failed, sources = set(), []
        # A mirror ignoring the Range request must not discard the saved prefix.
        replies = [Response(self.data), TimeoutError(), Response(b"3456789", content_range="bytes 3-9/10")]
        with patch.object(downloads, "request", side_effect=replies) as req:
            self.mirrored(failed, sources)
        self.assertEqual([x.args[1] for x in req.call_args_list], [3, 3, 3])
        self.assertEqual(req.call_args.args[0], self.url)
        self.assertEqual(failed, {"pypi.tuna.tsinghua.edu.cn", "mirrors.aliyun.com"})
        self.assertEqual([x[1] for x in sources], [3, 3, 3])
        self.full.unlink()
        with patch.object(downloads, "request", return_value=Response(self.data)) as req:
            self.mirrored(failed, sources)
            req.assert_called_once_with(self.url, 0)

    def test_mirror_cannot_override_pinned_hash_or_torch_build(self):
        row = online.packages(pins(ROOT / "LP-Trainer"))["torch"]
        hosts = list(map(downloads.endpoint, downloads.mirror_urls(row["url"])))
        self.assertEqual([h.hostname for h in hosts], ["mirrors.aliyun.com", "mirrors.nju.edu.cn"])
        for host in hosts:
            self.assertTrue(host.path.endswith(downloads.endpoint(row["url"]).path.split("/whl/")[1]))
        self.assertEqual(downloads.mirror_urls("https://example.org/whl/file"), ())
        failed, sources = set(), []
        with patch.object(downloads, "request", side_effect=[Response(b"X"*10), Response(self.data)]):
            self.mirrored(failed, sources)
        self.assertEqual(failed, {"pypi.tuna.tsinghua.edu.cn"})
        self.assertEqual(sources[-1], ("mirrors.aliyun.com", 0))
        self.assertEqual(self.full.read_bytes(), self.data)

    def test_corruption_invalid_range_and_wrong_size_do_not_activate(self):
        self.full.write_bytes(b"existing")
        for response in (Response(b"X"*10), Response(b"01234"), Response(self.data, content_range="bytes 2-11/12")):
            with patch.object(downloads, "request", return_value=response), self.assertRaises(UserError):
                self.download()
            self.assertEqual(self.full.read_bytes(), b"existing")

    def test_parallel_ranges_join_in_order(self):
        payload = bytes(range(256)) * 50000
        self.part.write_bytes(payload[:177])
        requests = []

        def read_range(url, start, end):
            requests.append((start, end))
            return Response(payload[start:end+1], content_range=f"bytes {start}-{end}/{len(payload)}")

        with patch.object(downloads, "request", side_effect=read_range):
            checksum = downloads._large(self.url, self.part, len(payload), 177, self.progress.append)
        self.assertEqual(self.part.read_bytes(), payload)
        self.assertEqual(checksum, hashlib.sha256(payload).hexdigest())
        self.assertGreaterEqual(len(requests), 3)
        self.assertEqual(self.progress, sorted(self.progress))

    def test_transient_segment_timeout_does_not_discard_a_fast_mirror(self):
        url = downloads.mirror_urls(self.url)[0]
        replies = [TimeoutError(), Response(self.data[2:7], content_range="bytes 2-6/10")]
        with patch.object(downloads, "request", side_effect=replies) as req, patch.object(downloads.time, "sleep"):
            self.assertEqual(downloads._range(url, 2, 6, 10), self.data[2:7])
        self.assertEqual(req.call_count, 2)

    def test_manifest_must_match_every_pin_and_official_wheel_domain(self):
        lock = pins(ROOT / "LP-Trainer")
        packages = online.packages(lock)
        self.assertEqual(len(packages), len(lock))
        file = self.work / "manifest.json"
        for url in ("http://files.pythonhosted.org/a", "https://example.org/torch.whl",
                    "https://admin@download.pytorch.org/a", "https://download.pytorch.org/a?extra=1"):
            packages["torch"]["url"] = url
            file.write_text(json.dumps(packages))
            with self.assertRaises(UserError):
                online.packages(lock, file)
        with self.assertRaises(UserError):
            online.packages({**lock, "torch": "0.0.1"})

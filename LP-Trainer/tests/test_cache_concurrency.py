"""Event-driven tests of concurrent reads, cache reuse and cancellation."""

import os
import tempfile
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lp_trainer import cache
from lp_trainer.data import tensor_cache
from lp_trainer.files import UserError
from lp_trainer.prefetch import Lookahead, ordered_reads


class CacheConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.samples = [dict(image=str(i), latents=f"{2*i:064x}", text=f"{2*i+1:064x}") for i in range(10)]
        self.emitted = []
        self.run_data = self.make_run("test")
        for i, sample in enumerate(self.samples):
            for kind in ("latents", "text"):
                file = cache._path(self.run_data, kind, sample[kind])
                cache._store(self.run_data, sample, kind, file, torch.full((4, 8), float(i)))
        self.reader = cache.Reader(self.run_data)

    def make_run(self, name):
        root = Path(self.temp).resolve()
        model = SimpleNamespace(cache_dtype=lambda _: "F32", valid_shape=lambda *_: True)
        return SimpleNamespace(
            directory=root / name, component=model, parts={}, run_id=name, stopping=lambda: False,
            inputs={"samples": self.samples, "conditions": {}},
            cfg={"runtime": {"ram_cache_mib": 1, "cache_dir": str(root / "shared"), "prefetch_batches": 2}},
            emit=lambda kind, **kw: self.emitted.append((get_ident(), kind, kw)),
        )

    def test_unrelated_hit_does_not_wait_for_slow_prefetch(self):
        a, b = self.samples[:2]
        reader = self.reader
        reader.tensor(a, "text", "cpu")
        began, release = Event(), Event()
        real = tensor_cache.load_file

        def slow(*args, **kwargs):
            began.set()
            self.assertTrue(release.wait(8))
            return real(*args, **kwargs)

        with patch.object(tensor_cache, "load_file", slow), ThreadPoolExecutor(2) as pool:
            fetching = pool.submit(reader.warm, b, "text")
            try:
                self.assertTrue(began.wait(4))
                hit = pool.submit(reader.tensor, a, "text", "cpu")
                self.assertEqual(hit.result(timeout=3).sum().item(), 0.)
                self.assertFalse(fetching.done())
            finally:
                release.set()
            fetching.result()
        self.assertEqual(reader.tensor(b, "text", "cpu").mean().item(), 1.)
        self.assertEqual(reader.stats()["prefetch_hits"], 1)
        self.assertEqual(reader.stats()["cache_requests"], 3)

    def test_equal_keys_share_one_read_and_propagate_failure(self):
        for fail, sample in zip((True, False), self.samples[2:4], strict=True):
            self.concurrent_read(fail, sample)

    def concurrent_read(self, fail, sample):
        began, joined, release = Event(), Event(), Event()
        real = tensor_cache.load_file

        class Observed(Future):
            def result(self, timeout=None):
                joined.set()
                return super().result(timeout)

        def delayed(*args, **kwargs):
            began.set()
            self.assertTrue(release.wait(8))
            if fail:
                raise OSError("synthetic read failure")
            return real(*args, **kwargs)

        with (patch.object(tensor_cache, "load_file", side_effect=delayed) as load,
              patch.object(tensor_cache, "Future", Observed), ThreadPoolExecutor(2) as pool):
            pending = pool.submit(self.reader.warm, sample, "text")
            try:
                self.assertTrue(began.wait(4))
                same = pool.submit(self.reader.tensor, sample, "text", "cpu")
                self.assertTrue(joined.wait(4))
            finally:
                release.set()
            if fail:
                for future in (pending, same):
                    with self.assertRaisesRegex(OSError, "synthetic read failure"):
                        future.result(timeout=3)
            else:
                pending.result()
                same.result().zero_()
                self.assertEqual(self.reader.stats()["prefetch_joined"], 1)
            self.assertEqual(load.call_count, 1)
        self.assertEqual(self.reader.tensor(sample, "text", "cpu").mean().item(), float(sample["image"]))
        self.assertFalse(self.reader._loading)

    def test_change_during_load_never_enters_ram(self):
        sample, reader = self.samples[1], self.reader
        real = tensor_cache.load_file

        def touch(path, **kwargs):
            tensor = real(path, **kwargs)
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
            return tensor

        with patch.object(tensor_cache, "load_file", touch), self.assertRaisesRegex(UserError, "缓存发生改变"):
            reader.warm(sample, "text")
        self.assertEqual(reader.stats()["ram_cache_peak_bytes"], 0)
        self.assertFalse(reader._loading)

    def test_lookahead_budget_counts_shared_keys_once(self):
        row = self.samples[0]
        reader = self.reader
        reader._limit = sum(reader.files[row[k]][1][0] for k in ("text", "latents"))
        self.assertEqual(reader.prefetch_end(self.samples, [[0], [0], [1]], 0, 3), 2)
        with Lookahead(reader, self.run_data) as ahead:
            ahead.schedule([[0], [1], [2]], 0)
            self.assertFalse(ahead.pending)
        self.assertEqual(reader.stats()["cache_reads"], 0)

    def test_negative_side_is_prefetched_and_charged_against_memory_budget(self):
        row = self.samples[0]
        neg = row["negative"] = {"latents": self.samples[1]["latents"]}
        reader = cache.Reader(self.run_data)
        names = [row["latents"], row["text"], neg["latents"]]
        reader._limit = sum(reader.files[k][1][0] for k in names) - 1
        self.assertEqual(reader.prefetch_end(self.samples, [[0]], 0, 1), 0)
        reader._limit += 1
        self.assertEqual(reader.prefetch_end(self.samples, [[0]], 0, 1), 1)
        Lookahead(reader, self.run_data).warm([0])
        self.assertEqual(reader.stats()["prefetched"], 3)
        self.assertTrue(torch.equal(reader.tensor(neg, "latents", "cpu"), torch.ones(1, 4, 8)))
        self.assertEqual(reader.stats()["prefetch_hits"], 1)

    def test_shared_parallel_copy_verified_without_model_or_cross_run_links(self):
        for sample in self.samples:
            key = sample["text"]
            file = cache._path(self.run_data, "text", key)
            self.assertTrue(cache._shared(self.run_data, sample, "text", file, publish=True))
        dest = self.make_run("dest")
        self.assertEqual(cache.encode(dest, "text"), 0)
        self.assertEqual(self.emitted[-1][2]["shared_hits"], len(self.samples))
        self.assertTrue(all(thread == get_ident() for thread, _, _ in self.emitted))
        for sample in self.samples:
            key = sample["text"]
            local = cache._path(dest, "text", key)
            shared = cache._path(dest, "text", key, shared=True)
            self.assertFalse(local.samefile(shared))
            self.assertTrue(cache._valid(dest, sample, "text", local))
        old = local.read_bytes()
        with patch.object(cache.shutil, "copyfile", lambda _, path: path.write_bytes(b"corrupt")):
            self.assertFalse(cache._shared(dest, sample, "text", local, publish=False))
        self.assertEqual(local.read_bytes(), old)
        self.assertEqual(shared.read_bytes(), old)

    def test_stop_bound_is_four_files(self):
        calls = []
        run = self.make_run("other")
        run.stopping = lambda: bool(calls)
        self.assertEqual(list(ordered_reads(run, lambda i: calls.append(i) or i, tuple(range(15)))), list(range(4)))
        self.assertCountEqual(calls, range(4))

"""Bounded CPU tensor cache shared by the training thread and its lookahead reader."""

from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock

from safetensors.torch import load_file

from ..files import UserError
from .encoding_plan import training_tensors


def stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def _unchanged(path, expected):
    if stamp(path) != expected:
        raise UserError(f"训练中缓存发生改变 {path.name}")


class TensorCache:
    """One owner per in-flight key. No file access, tensor copies or waits inside the LRU lock."""

    def __init__(self, files, limit):
        self.files = files
        self._limit = limit
        self._lock = Lock()
        self._hot = OrderedDict()
        self._loading = {}
        self._ready = set()
        self._bytes = self._peak_bytes = self._evictions = 0
        self._reads = self._hits = self._requests = 0
        self._prefetched = self._used = self._joined = self._limited = 0

    def _insert(self, key, value, prefetch):
        size = value.nbytes
        while self._hot and self._bytes + size > self._limit:
            old, removed = self._hot.popitem(last=False)
            self._bytes -= removed.nbytes
            self._ready.discard(old)
            self._evictions += 1
        self._hot[key] = value
        self._bytes += size
        self._peak_bytes = max(self._peak_bytes, self._bytes)
        if prefetch:
            self._prefetched += 1
            self._ready.add(key)

    def _read(self, key, kind, *, prefetch=False):
        path, expected = self.files[key]
        if not prefetch:
            # An actual use must recheck the source even on an immediate RAM hit.
            _unchanged(path, expected)
        with self._lock:
            if prefetch and (key in self._hot or key in self._loading or expected[0] > self._limit):
                return
            if not prefetch:
                self._requests += 1
            value = self._hot.get(key)
            if value is not None:
                self._hot.move_to_end(key)
                self._hits += 1
                if key in self._ready:
                    self._ready.remove(key)
                    self._used += 1
                return value
            pending = self._loading.get(key)
            if pending is None:
                self._reads += 1
                # A disabled RAM cache has no lookahead worker.
                owner = self._loading[key] = Future() if self._limit else None
        if pending is not None:
            value = pending.result()
            _unchanged(path, expected)
            with self._lock:
                if key in self._ready and self._hot.get(key) is value:
                    self._ready.remove(key)
                    self._joined += 1
            return value
        try:
            if prefetch:
                _unchanged(path, expected)
            value = load_file(path, device="cpu")[kind].unsqueeze(0)
            keep = value.nbytes <= self._limit
            if keep:
                # Release the file mapping before publication, particularly on Windows.
                value = value.clone()
            _unchanged(path, expected)
            if keep:
                with self._lock:
                    self._insert(key, value, prefetch)
            if owner is not None:
                owner.set_result(value)
            return value
        except BaseException as exc:
            if owner is not None:
                owner.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._loading.pop(key, None)

    def prefetch_end(self, samples, batches, offset, end):
        """Never prefetch more distinct bytes than fit alongside the current batch."""
        available = self._limit
        seen = set()
        for i in range(offset, end):
            for index in batches[i]:
                for sample, field in training_tensors(samples[index]):
                    key = sample[field]
                    if key and key not in seen:
                        seen.add(key)
                        # Include the small safetensors header for a conservative bound.
                        available -= self.files[key][1][0]
                        if available < 0:
                            self._limited += 1
                            return i
        return end

    def warm(self, sample, kind):
        self._read(sample[kind], kind, prefetch=True)

    def tensor(self, sample, kind, device):
        # Callers must not be able to mutate a future read. CPU tensors in the LRU
        # are immutable, so a CUDA copy can be enqueued on the consumer stream.
        value = self._read(sample[kind], kind)
        return value.to(device, copy=True, non_blocking=True)

    def load(self, sample, device):
        return tuple(self.tensor(sample, kind, device) for kind in ("latents", "text"))

    def stats(self):
        with self._lock:
            values = dict(cache_reads=self._reads, ram_cache_hits=self._hits, ram_cache_peak_bytes=self._peak_bytes)
            if self._limit:
                values.update(cache_requests=self._requests, cache_evictions=self._evictions,
                              ram_cache_limit_bytes=self._limit)
            if self._limited:
                values["prefetch_limited"] = self._limited
            if self._prefetched:
                values.update(prefetched=self._prefetched, prefetch_hits=self._used, prefetch_joined=self._joined)
            return values

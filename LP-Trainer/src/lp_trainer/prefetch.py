"""One CPU worker, bounded lookahead in microbatches, no device buffers or RNG."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


class Lookahead:
    def __init__(self, reader, run):
        self.reader = reader
        self.depth = run.cfg["runtime"].get("prefetch_batches", 0)
        self.samples = run.inputs["samples"]
        self.pending = deque()
        self.batches = None
        self.pool = None
        self.until = 0

    def __enter__(self):
        if self.depth:
            self.pool = ThreadPoolExecutor(1, thread_name_prefix="lp-prefetch")
        return self

    def __exit__(self, *_):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def warm(self, indices):
        for index in indices:
            sample = self.samples[index]
            for key in ("latents", "text", "mask"):
                if key in sample:
                    self.reader.warm(sample, key)

    def schedule(self, batches, offset):
        # Retire consumed/finished jobs. A prefetched file still goes through
        # the same stamp check on its actual read, including RAM hits.
        if batches is not self.batches:
            self.batches, self.until = batches, offset + 1
            for _, future in self.pending:
                future.cancel()
            self.pending.clear()
        while self.pending:
            i, future = self.pending[0]
            if future.done():
                self.pending.popleft()
                future.result()
            elif i <= offset and future.cancel():
                self.pending.popleft()
            else:
                break
        self.until = max(self.until, offset + 1)
        while len(self.pending) < self.depth and self.until < min(len(batches), offset + self.depth + 1):
            i = self.until
            self.pending.append((i, self.pool.submit(self.warm, batches[i])))
            self.until += 1

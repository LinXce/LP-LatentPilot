"""Run-local caches plus optional content-addressed reuse between independent runs."""

import shutil
import time
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from threading import RLock

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file

from .data.samples import read_mask
from .files import UserError, atomic_file, exclusive_lock, plain_path, read_json, sha256, write_json
from .runtime import peak, select_device

_DTYPES = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16"}
_NAMES = {v: str(k) for k, v in _DTYPES.items()}


def _compatible(run, sample, kind, dtype, shape):
    return (dtype == run.component.cache_dtype(kind)
            and run.component.valid_shape(run.cfg, run.parts, sample, kind, shape))


def _path(run, kind, key, shared=False):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise UserError("缓存标识无效")
    root = Path(run.cfg["runtime"]["cache_dir"]) if shared else run.directory / "cache"
    return plain_path(root / kind / f"{key}.safetensors")


def _valid(run, sample, kind, path, shared=False, *, text_lengths=None):
    if not path.is_file():
        return False
    try:
        meta = read_json(plain_path(path.with_suffix(".json")))
        if (meta.get("key") != sample[kind] or meta.get("run_id") != ("shared" if shared else run.run_id)
                or meta.get("sha256") != sha256(path)):
            return False
        with safe_open(path, framework="pt") as f:
            if list(f.keys()) != [kind] or (f.metadata() or {}).get("key") != sample[kind]:
                return False
            tensor = f.get_slice(kind)
            shape = tensor.get_shape()
            dtype = tensor.get_dtype()
            valid = (meta.get("shape") == shape and meta.get("dtype") == _NAMES.get(dtype)
                     and _compatible(run, sample, kind, dtype, shape))
            if valid and kind == "text" and text_lengths is not None:
                text_lengths[sample["text"]] = shape[0] if shape else 0
            return valid
    except (OSError, ValueError, SafetensorError):
        return False


def _store(run, sample, kind, path, tensor):
    if (not _compatible(run, sample, kind, _DTYPES.get(tensor.dtype), tensor.shape)
            or not torch.isfinite(tensor).all()):
        raise UserError(f"{sample['image']} 的 {kind} 编码类型、形状或数值异常")
    with atomic_file(path) as tmp:
        save_file({kind: tensor.contiguous()}, tmp, metadata={"key": sample[kind]})
    write_json(path.with_suffix(".json"), {
        "key": sample[kind], "run_id": run.run_id, "shape": list(tensor.shape),
        "dtype": str(tensor.dtype), "sha256": sha256(path),
    })


def _shared(run, sample, kind, private, *, publish):
    if not run.cfg["runtime"]["cache_dir"]:
        return False
    shared = _path(run, kind, sample[kind], shared=True)
    if not publish and not shared.is_file():
        return False
    try:
        shared.parent.mkdir(parents=True, exist_ok=True)
        # Published files are immutable. Atomic replacement and the second digest
        # check below protect readers even during repair of a corrupt cache entry.
        # Two ordinary readers need not hold the directory's writer lock.
        with exclusive_lock(shared.parent / ".cache.lock") if publish else nullcontext():
            valid = _valid(run, sample, kind, shared, shared=True)
            if valid == publish:
                return False
            source, target = (private, shared) if publish else (shared, private)
            meta = read_json(plain_path(source.with_suffix(".json")))
            if meta.get("key") != sample[kind] or meta.get("run_id") != (run.run_id if publish else "shared"):
                raise UserError("复制期间缓存标识变化")
            # Never hard-link a writable run file to another user's or run's cache.
            with atomic_file(target) as tmp:
                shutil.copyfile(source, tmp)
                if sha256(tmp) != meta.get("sha256"):
                    raise UserError("复制期间缓存内容变化")
            write_json(target.with_suffix(".json"),
                       {**meta, "run_id": "shared" if publish else run.run_id})
            return True
    except (OSError, ValueError) as exc:
        run.emit("warning", message=f"共享缓存不可用，继续使用本次任务缓存。{exc}")
        return False


def _items(run, kind):
    if kind == "text":
        return [*run.inputs["samples"], *run.inputs["conditions"].values()]
    return run.inputs["samples"]


def _encode_groups(run, encoder, kind, pending, size, total, hits, reused):
    completed = hits
    from .data.encoding_plan import chunks
    for chunk, missing in chunks(pending, kind, encoder, size):
        if run.stopping():
            return
        tensors = encoder.batch(chunk)
        if len(tensors) != len(chunk):
            raise UserError("编码结果数量与批次不一致")
        for slot, sample in missing.items():
            tensor = tensors[slot]
            if run.stopping():
                return
            path = _path(run, kind, sample[kind])
            _store(run, sample, kind, path, tensor)
            _shared(run, sample, kind, path, publish=True)
            completed += 1
        run.emit("cache", stage="cache-" + kind, items=completed, total=total,
                 hits=hits, shared_hits=reused, batch_size=len(chunk), encoded=len(missing))


def encode(run, kind):
    started = time.monotonic()
    stage = "cache-" + kind
    device, encoder = None, None
    samples = _items(run, kind)
    seen, masks, pending = set(), set(), {}
    shared_keys = set()
    hits = reused = 0
    for i, sample in enumerate(samples, 1):
        if run.stopping():
            break
        key = sample[kind]
        if key in seen:
            hits += 1
        else:
            seen.add(key)
            file = _path(run, kind, key)
            if _valid(run, sample, kind, file):
                hits += 1
            elif _shared(run, sample, kind, file, publish=False):
                hits += 1
                reused += 1
                shared_keys.add(key)
            else:
                pending[key] = sample
        if kind == "latents" and "mask" in sample and sample["mask"] not in masks:
            path = _path(run, "mask", sample["mask"])
            if not _valid(run, sample, "mask", path):
                if not _shared(run, sample, "mask", path, publish=False):
                    _store(run, sample, "mask", path, read_mask(sample, stride=run.component.stride))
                    _shared(run, sample, "mask", path, publish=True)
            masks.add(sample["mask"])
        if i % 128 == 0:
            run.emit("cache_scan", stage=stage, scanned=i, total=len(samples), pending=len(pending))

    # Identify all actual misses before tokenization, including captions that
    # are cached after the first missing item. Do not load a model on a hit.
    if pending and not run.stopping():
        device = select_device(run.cfg, image_encoding=kind == "latents")
        encoder = run.component.encoder(kind, run, device, list(pending.values()))
    size = run.cfg["runtime"].get("vae_batch_size" if kind == "latents" else "text_encoder_batch_size", 1)
    batched = size > 1 and encoder is not None and not run.stopping()
    if batched:
        _encode_groups(run, encoder, kind, pending, size, len(samples), hits, reused)
    encoded = shared_done = 0
    for i, sample in enumerate(() if batched else samples, 1):
        if run.stopping():
            break
        key = sample[kind]
        if key in pending:
            file = _path(run, kind, key)
            _store(run, sample, kind, file, encoder(sample))
            _shared(run, sample, kind, file, publish=True)
            del pending[key]
            encoded += 1
        if key in shared_keys:
            shared_keys.remove(key)
            shared_done += 1
        if i == len(samples) or i % 32 == 0 or encoder is not None:
            run.emit("cache", stage=stage, items=i, total=len(samples),
                     hits=i - encoded, shared_hits=shared_done)
    if run.stopping():
        run.emit("stopped", stage=stage, saved=False, seconds=round(time.monotonic() - started, 4),
                 **peak(device))
        return 130
    write_json(run.directory / "cache" / kind / "index.json", {
        "run_id": run.run_id, "keys": sorted(seen), "items": len(samples),
    })
    run.emit("stage", stage=stage, status="completed", items=len(samples), hits=hits,
             shared_hits=reused, encoding_device=device.type if device is not None else None,
             seconds=round(time.monotonic() - started, 4), **peak(device))
    return 0


class Reader:
    """Verify the complete cache before the first update, then detect changed files."""

    def __init__(self, run):
        self.files = {}
        self._hot = OrderedDict()
        self._lock = RLock()
        self._prefetched = 0
        self._limit = run.cfg["runtime"]["ram_cache_mib"] * 2**20
        self._bytes = self._peak_bytes = self._reads = self._hits = 0
        text_lengths = {}
        for sample in _items(run, "text"):
            for kind in ("latents", "text", "mask"):
                key = sample.get(kind)
                if not key or key in self.files:
                    continue
                path = _path(run, kind, key)
                if not _valid(run, sample, kind, path, text_lengths=text_lengths):
                    stage = "text" if kind == "text" else "latents"
                    raise UserError(f"{sample['image']} 的缓存无效，请重新执行 cache-{stage}")
                self.files[key] = (path, self.stamp(path))
        training = [*run.inputs["samples"]]
        if "empty" in run.inputs["conditions"]:
            training.append(run.inputs["conditions"]["empty"])
        self.max_training_tokens = max(text_lengths[s["text"]] for s in training)

    @staticmethod
    def stamp(path: Path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino

    def _read(self, sample, kind, *, prefetch=False):
        path, stamp = self.files[sample[kind]]
        if self.stamp(path) != stamp:
            raise UserError(f"训练中缓存发生改变 {path.name}")
        key = sample[kind]
        cached = self._hot.get(key)
        if prefetch and (cached is not None or stamp[0] > self._limit):
            return None
        if cached is not None:
            self._hot.move_to_end(key)
            self._hits += 1
        else:
            self._reads += 1
            value = load_file(path, device="cpu")[kind].unsqueeze(0)
            if value.nbytes > self._limit:
                return value
            while self._hot and self._bytes + value.nbytes > self._limit:
                self._bytes -= self._hot.popitem(last=False)[1].nbytes
            # Do not hold a file mapping that could prevent replacement on Windows.
            cached = self._hot[key] = value.clone()
            self._bytes += cached.nbytes
            if prefetch:
                self._prefetched += 1
            self._peak_bytes = max(self._peak_bytes, self._bytes)
        return cached

    def warm(self, sample, kind):
        with self._lock:
            self._read(sample, kind, prefetch=True)

    def tensor(self, sample, kind, device):
        with self._lock:
            cached = self._read(sample, kind)
        # Training and preview code must never be able to mutate another read.
        return cached.to(device, copy=True)

    def stats(self):
        return {"cache_reads": self._reads, "ram_cache_hits": self._hits,
                **({"prefetched": self._prefetched} if self._prefetched else {}),
                "ram_cache_peak_bytes": self._peak_bytes}

    def load(self, sample, device):
        return tuple(self.tensor(sample, kind, device) for kind in ("latents", "text"))

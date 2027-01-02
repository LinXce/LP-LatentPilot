"""Run-local caches plus optional content-addressed reuse between independent runs."""

import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from .data.encoding_plan import training_tensors
from .data.pixels import read_mask
from .data.tensor_cache import TensorCache, stamp
from .files import UserError, atomic_file, exclusive_lock, plain_path, read_json, sha256, write_json
from .prefetch import ordered_reads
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


def _valid(run, sample, kind, path, shared=False, *, text_lengths=None, metadata=None, verify=True):
    if not path.is_file():
        return False
    try:
        meta = metadata if metadata is not None else read_json(plain_path(path.with_suffix(".json")))
        if (meta.get("key") != sample[kind] or meta.get("run_id") != ("shared" if shared else run.run_id)
                or (verify and meta.get("sha256") != sha256(path))):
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


def _shared(run, sample, kind, private, *, publish, warn=None):
    if not run.cfg["runtime"]["cache_dir"]:
        return False
    shared = _path(run, kind, sample[kind], shared=True)
    if not publish and not shared.is_file():
        return False
    try:
        shared.parent.mkdir(parents=True, exist_ok=True)
        # Published files are immutable. A consumer verifies the bytes it actually
        # copied, even if a writer repaired the source while the copy was in flight.
        with exclusive_lock(shared.parent / ".cache.lock") if publish else nullcontext():
            if publish and _valid(run, sample, kind, shared, shared=True):
                return False
            source, target = (private, shared) if publish else (shared, private)
            meta = read_json(plain_path(source.with_suffix(".json")))
            if meta.get("key") != sample[kind] or meta.get("run_id") != (run.run_id if publish else "shared"):
                raise UserError("复制期间缓存标识变化")
            if not publish and not _valid(run, sample, kind, source, True, metadata=meta, verify=False):
                return False
            # Never hard-link a writable run file to another user's or run's cache.
            with atomic_file(target) as tmp:
                shutil.copyfile(source, tmp)
                if not _valid(run, sample, kind, tmp, shared=not publish, metadata=meta):
                    raise UserError("复制期间缓存内容变化")
            write_json(target.with_suffix(".json"),
                       {**meta, "run_id": "shared" if publish else run.run_id})
            return True
    except (OSError, ValueError) as exc:
        message = f"共享缓存不可用，继续使用本次任务缓存。{exc}"
        if warn is None:
            run.emit("warning", message=message)
        else:
            warn(message)
        return False


def _items(run, kind):
    from .data.sliders import cache_items

    return cache_items(run.inputs, kind)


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

    if pending and run.cfg["runtime"]["cache_dir"] and not run.stopping():
        def reuse(sample):
            key = sample[kind]
            messages = []
            hit = _shared(run, sample, kind, _path(run, kind, key), publish=False, warn=messages.append)
            return key, hit, messages

        # Input order and all events stay on the main thread. Never ask two workers
        # to copy the same key, even when multiple files share a caption.
        candidates = tuple(pending.values())
        for i, (key, hit, messages) in enumerate(ordered_reads(run, reuse, candidates), 1):
            for message in messages:
                run.emit("warning", message=message)
            if hit:
                del pending[key]
                hits += 1
                reused += 1
                shared_keys.add(key)
            if i % 128 == 0:
                run.emit("cache_scan", stage=stage, scanned=len(samples), total=len(samples), pending=len(pending))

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


class Reader(TensorCache):
    """Verify the complete cache before the first update, then detect changed files."""

    def __init__(self, run):
        files, text_lengths = {}, {}
        for sample in _items(run, "text"):
            for member, kind in training_tensors(sample):
                key = member[kind]
                if key in files:
                    continue
                path = _path(run, kind, key)
                source = stamp(path) if path.is_file() else None
                if (source is None or not _valid(run, member, kind, path, text_lengths=text_lengths)
                        or source != stamp(path)):
                    stage = "text" if kind == "text" else "latents"
                    raise UserError(f"{member['image']} 的缓存无效，请重新执行 cache-{stage}")
                files[key] = (path, source)
        super().__init__(files, run.cfg["runtime"]["ram_cache_mib"] * 2**20)
        from .data.caption_variants import texts

        training = list(texts(run.inputs["samples"]))
        training.extend(s for k, s in run.inputs["conditions"].items() if k.startswith("slider_"))
        if "empty" in run.inputs["conditions"]:
            training.append(run.inputs["conditions"]["empty"])
        self.max_training_tokens = max(text_lengths[s["text"]] for s in training)

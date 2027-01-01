"""Optimizer contract shared by static planning, update code and pickle-free checkpoints."""

from importlib import metadata
from math import isfinite, prod

from .files import UserError

EIGHT_BIT = ("adamw8bit", "lion8bit")
OPTIMIZERS = ("adamw", "adamw8bit", "lion", "lion8bit", "muon", "adafactor", "prodigy")
BNB_VERSION = "0.51.0"
MIN_8BIT_SIZE = 4096
BLOCK_SIZE = 256
PRODIGY_D0 = 1e-6
PRODIGY_FIELDS = ("prodigy_d_coef", "prodigy_bias_correction", "prodigy_safeguard_warmup")
MUON_BLOCK_SIZE = 32
MUON_PRECISIONS = {"muon_momentum_precision": ("fp32", "int8"),
                   "muon_orthogonalization_precision": ("bf16", "fp32")}
MUON_DEFAULTS = {key: values[0] for key, values in MUON_PRECISIONS.items()}
MUON_FIELDS = ("momentum", "nesterov", "ns_steps", "adjust_lr_fn", "muon_batch", "muon_update", *MUON_PRECISIONS)


def muon_precisions(options):
    """Missing keys are the original Muon contract, including in pre-0.4.19 checkpoints."""
    if not isinstance(options, dict):
        raise UserError("Muon 缺少优化器设置")
    values = {k: options.get(k, v) for k, v in MUON_DEFAULTS.items()}
    for key, value in values.items():
        if value not in MUON_PRECISIONS[key]:
            raise UserError(f"training.{key} 不支持该精度")
    return values


def muon_blocks(n):
    return (n + MUON_BLOCK_SIZE - 1) // MUON_BLOCK_SIZE


def unused_options(kind):
    if kind != "adamw":
        yield "adamw_update"
    if kind != "muon":
        yield from MUON_FIELDS
    if kind != "prodigy":
        yield from PRODIGY_FIELDS
    if kind != "adafactor":
        yield "adafactor_clip_threshold"
    if kind in ("lion", "lion8bit"):
        yield "eps"
    if kind in ("muon", "adafactor"):
        yield from ("beta1", "beta2")


def bnb_version():
    """A metadata-only check. The service never imports torch or initializes CUDA."""
    try:
        return metadata.version("bitsandbytes")
    except metadata.PackageNotFoundError:
        return None


def check_dependency(kind):
    if kind in EIGHT_BIT and bnb_version() != BNB_VERSION:
        raise UserError(f"training.optimizer 选择 {kind} 需要在训练环境安装 bitsandbytes=={BNB_VERSION}，"
                        "请更新引擎依赖或切换优化器")


def slot_layout(kind, shape, options=None):
    """Tensor slots on disk. Codebooks are immutable and shared by the pinned 8-bit backend."""
    shape = tuple(shape)
    if kind == "muon":
        if (options or {}).get("muon_momentum_precision") == "int8":
            return {"momentum_buffer": ("I8", shape), "momentum_scale": ("F32", (muon_blocks(prod(shape)),))}
        return {"momentum_buffer": ("F32", shape)}
    if kind == "prodigy":
        return {key: ("F32", shape) for key in ("p0", "s", "exp_avg", "exp_avg_sq")}
    if kind in ("adamw", "lion"):
        slots = {"step": ("F32", ()), "exp_avg": ("F32", shape)}
        if kind == "adamw":
            slots["exp_avg_sq"] = ("F32", shape)
        return slots
    slots = {"step": ("I64", ())}
    if kind == "adafactor":
        slots["RMS"] = ("F32", ())
        if len(shape) >= 2:
            slots["exp_avg_sq_row"] = ("F32", shape[:-1])
            slots["exp_avg_sq_col"] = ("F32", (*shape[:-2], shape[-1]))
        else:
            slots["exp_avg_sq"] = ("F32", shape)
        return slots
    if kind not in EIGHT_BIT:
        raise UserError(f"不支持的优化器 {kind}")
    n = prod(shape)
    for i in range(1, 3 if kind == "adamw8bit" else 2):
        if n < MIN_8BIT_SIZE:
            slots[f"state{i}"] = ("F32", shape)
        else:
            slots[f"state{i}"] = ("U8", shape)
            slots[f"absmax{i}"] = ("F32", ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,))
    return slots


def buffer_bytes(kind, count, shapes=(), options=None):
    """Persistent tensor buffers, excluding step counters and shared lookup tables."""
    if kind == "muon" and (options or {}).get("muon_momentum_precision") == "int8":
        # Block boundaries never cross a matrix, even for small LoKr factors.
        if shapes:
            return count + 4 * sum(muon_blocks(prod(shape)) for shape in shapes)
        return 5 * count  # Upper bound when the component cannot supply matrix shapes.
    if shapes and (kind in EIGHT_BIT or kind == "adafactor"):
        return sum(prod(size) * (1 if dtype == "U8" else 4) for shape in shapes
                   for name, (dtype, size) in slot_layout(kind, shape).items() if name != "step")
    # A component without a static layout must allow for unquantized small parameters.
    copies = {"adamw": 2, "adamw8bit": 2, "adafactor": 3, "prodigy": 4}.get(kind, 1)
    return 4 * count * copies


def prodigy_progress(state):
    """Validate the one global estimator, including steps skipped at zero scheduled LR."""
    progress = state.get("prodigy")
    if (not isinstance(progress, dict) or progress.keys() != {"updates", "d", "numerator"}
            or type(progress["updates"]) is not int or not 0 <= progress["updates"] <= state["step"]
            or any(type(progress[k]) not in (float, int) or not isfinite(progress[k])
                   for k in ("d", "numerator"))
            or progress["d"] < PRODIGY_D0):
        raise UserError("Prodigy 全局更新状态无效")
    return progress

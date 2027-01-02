"""Capability checks shared by CUDA workers and the context-free Canvas planner."""


def flash_environment(cfg):
    """Identify optional Flash binaries without importing torch in the service."""
    rt = cfg["runtime"]
    if ("moss_flash_varlen" not in rt or rt.get("device") != "cuda"
            or cfg["training"].get("batch_size", 1) < 2):
        return ()
    import os
    from importlib.util import find_spec

    items = []
    for name in ("flash_attn", "flash_attn_2_cuda", "lp_flash_bf16_128"):
        try:
            spec = find_spec(name)
            if spec and spec.origin:
                stat = os.stat(spec.origin)
                items.append((name, stat.st_size, stat.st_mtime_ns))
        except (OSError, ImportError, ValueError):
            continue
    return tuple(items)


def indexed_device(device):
    """Resolve a CUDA alias for allocator APIs and tensor comparisons only.

    Keep the configured device name intact for checkpoint and cache identity.
    """
    if device.type == "cuda" and device.index is None:
        import torch

        return torch.device("cuda", torch.cuda.current_device())
    return device


def cuda_driver_version():
    """Called only by CUDA workers. No driver load on module import."""
    import ctypes
    import sys

    try:
        lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        version = ctypes.c_int()
        if lib.cuDriverGetVersion(ctypes.byref(version)) == 0:
            return version.value
    except (OSError, AttributeError):
        pass
    return None


def _valid(capability):
    return (isinstance(capability, (tuple, list)) and len(capability) == 2
            and all(type(value) is int and value >= 0 for value in capability) and capability[0] > 0)


def native_bf16(capability):
    return _valid(capability) and capability[0] >= 8


def tuned_moss(capability):
    """Optimizations calibrated for the SM 120 memory and compute balance."""
    return _valid(capability) and tuple(capability) == (12, 0)


def moss_query_rows(rows, batch_size):
    """Largest possible storage of cropped MOSS SDPA outputs, including per-image padding."""
    if 2048 <= rows <= 65535 * batch_size:
        items = min(batch_size, rows // 2048)
        return (rows + 63 * items) // 64 * 64
    return rows


def nvfp4_backward(capability):
    return _valid(capability) and capability[0] in (10, 12)


def nvfp4_forward(capability):
    # The synchronous warp instruction used here is specific to the SM12x
    # family. The cuBLAS implementation of INT8 -> FP4 dX has different limits.
    return _valid(capability) and tuple(capability) in ((12, 0), (12, 1))


def fp8_gemm(capability):
    return _valid(capability) and tuple(capability) >= (8, 9)


def int8_gemm(capability, auto):
    # The auto tile heuristic is calibrated only for SM 120. Other supported
    # cards can opt in to the existing guarded implementation explicitly.
    return tuned_moss(capability) if auto else native_bf16(capability)


def filter_candidates(states, runtime, capability):
    """Filter only implementations known to reject this hardware at runtime."""
    if not _valid(capability):
        return states
    gemm = int8_gemm(capability, runtime.get("int8_gemm", "auto") == "auto")
    supported = {
        "moss_flash_varlen": native_bf16(capability),
        "fp8_gemm": fp8_gemm(capability),
        "nvfp4_forward": nvfp4_forward(capability),
        "nvfp4_backward": nvfp4_backward(capability),
        "int8_gemm": gemm,
        "lokr_projection": gemm,
        **dict.fromkeys(("moss_gate_gradient", "moss_tile_order", "moss_frozen_ffn",
                         "moss_residual_fusion", "moss_cache_policy"), gemm),
        "moss_lokr_backward": native_bf16(capability),
        "moss_single_attention": native_bf16(capability),
    }
    # Only LoKr's FFN gate needs residual fusion. LoRA can keep its gate
    # when an ordinary INT8 GEMM is selected.
    if states.get("lokr_projection") == "candidate":
        supported["ffn_gate"] = gemm
    for key in ("fp8_decode", "grouped_gemm", "nvfp4_decode", "nf4_decode", "muon_update", "lokr_mix"):
        supported[key] = native_bf16(capability)
    return {name: "device" if state == "candidate" and not supported.get(name, True) else state
            for name, state in states.items()}

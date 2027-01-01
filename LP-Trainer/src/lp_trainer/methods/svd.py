"""Initialize one down projection at a time in the original input coordinate system."""

import math

import torch

from ..files import UserError
from ..models.quant import FrozenProjection, rotate_groups
from .calibration import moments
from .init_options import window


def base_weight(layer, device):
    if isinstance(layer, FrozenProjection):
        dense = layer.matrix(device, torch.float32)
        # LoRA sees the unrotated input. Never mutate a view of a frozen tensor.
        return rotate_groups(dense, layer.rotation) if layer.rotation else dense.clone()
    return layer.weight.detach().to(device=device, dtype=torch.float32, copy=True)


def right_basis(weight, stop, solver, seed):
    if solver == "exact" or (solver == "auto" and min(weight.shape) <= 512):
        return torch.linalg.svd(weight, full_matrices=False)[2][:stop]
    # Alternating QR on a narrow sketch keeps peak memory linear in the requested slice.
    n = min(min(weight.shape), stop + 16)
    generator = torch.Generator().manual_seed(seed)
    v = torch.randn((weight.size(1), n), generator=generator).to(weight.device)
    for _ in range(3):
        u = torch.linalg.qr(weight @ v, mode="reduced").Q
        v = torch.linalg.qr(weight.mT @ u, mode="reduced").Q
    _, _, small = torch.linalg.svd(weight @ v, full_matrices=False)
    return small[:stop] @ v.mT


@torch.no_grad()
def initialize_matrix(layer, options, seed, *, mean=None, stats=None, device=None):
    rank, _ = layer.down.shape
    start, step = window(options, rank)
    stop = start + step * (rank - 1) + 1
    if device is None:
        device = layer.down.device
    w = base_weight(layer.base, device)
    excluded = None
    if stats is not None:
        excluded = torch.argsort(stats, descending=True, stable=True)[:options["svd_drop_loud"]].to(device)
        w[:, excluded] = 0
    unit = None
    if mean is not None:
        unit = mean.to(device=device, dtype=w.dtype, copy=True)
        if excluded is not None:
            unit[excluded] = 0
        norm = unit.norm()
        if norm > 1e-12:
            unit.div_(norm)
            w.addr_(w @ unit, unit, alpha=-1)
        else:
            unit = None
    basis = right_basis(w, stop, options["svd_solver"], seed)[start:stop:step].contiguous()
    if excluded is not None:
        basis[:, excluded] = 0
    if unit is not None:
        basis.addr_(basis @ unit, unit, alpha=-1)
    lengths = basis.norm(dim=1, keepdim=True)
    if not torch.isfinite(lengths).all() or lengths.min() < 1e-5:
        raise UserError("SVD 初始化方向退化，请缩小切片或减少排除通道数")
    basis.div_(lengths)
    # Resolve the sign ambiguity for reproducibility across SVD backends.
    signs = basis.gather(1, basis.abs().argmax(1, keepdim=True)).sign()
    layer.down.copy_(basis * signs / math.sqrt(3.0))


@torch.no_grad()
def initialize_svd(run, reader, session, targets, device):
    stats = moments(run, reader, session, targets, device)
    if stats is None:
        return
    options = run.cfg["lora"]
    # Exact SVD can require several dense FP32 copies and large solver
    # workspaces. Only transfer the resulting low-rank basis to the adapter.
    solve_on = torch.device("cpu" if run.cfg["runtime"].get("low_vram") else device)
    run.emit("initializing", method=options["down_init"], completed=0, total=len(targets),
             solver_device=solve_on.type)
    for index, (name, layer) in enumerate(targets.items(), 1):
        if run.stopping():
            return
        initialize_matrix(layer, options, run.cfg["training"]["seed"] + index,
                          mean=stats.get("channel_mean", {}).get(name),
                          stats=stats.get("channel_stats", {}).get(name), device=solve_on)
        if index == len(targets) or index % 4 == 0:
            run.emit("initializing", method=options["down_init"], completed=index, total=len(targets))

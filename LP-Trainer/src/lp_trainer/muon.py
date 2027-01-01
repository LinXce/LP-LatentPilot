"""Shape-batched Muon for dense 2-D adapter parameters, with bounded workspaces."""

import math
from collections import defaultdict
from contextlib import nullcontext

import torch

from .components.memory import muon_batch_limit
from .muon_precision import dequantize, full_precision, quantize
from .optimizer_spec import MUON_DEFAULTS, muon_blocks, muon_precisions


def matrix_batches(params):
    matrices = defaultdict(list)
    for p in params:
        matrices[p.shape, p.device, p.dtype].append(p)
    for (shape, _, _), group_params in matrices.items():
        # A few MiB per stacked buffer, independent of the total number of layers.
        limit = muon_batch_limit(shape.numel())
        for start in range(0, len(group_params), limit):
            yield group_params[start:start+limit]


class MatrixMuon(torch.optim.Muon):
    """Store optimizer state with torch.optim.Muon's names for unbatched restores."""

    kernel_plan = None

    def __init__(self, params, *, batched=True, precision=None, **kwargs):
        super().__init__(params, **kwargs)
        self.batched = batched
        # Omit defaults in groups to preserve old checkpoint fingerprints.
        modes = muon_precisions(precision or {})
        overrides = {k: v for k, v in modes.items() if v != MUON_DEFAULTS[k]}
        for group in self.param_groups:
            group.update(overrides)

    def load_state_dict(self, state_dict):
        # PyTorch normally casts optimizer buffers to the parameter dtype.
        # Our signed codes round-trip exactly through FP32. Native checkpoints
        # use the explicit safetensors path and skip that cast altogether.
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            if group.get("muon_momentum_precision") == "int8":
                for p in group["params"]:
                    state = self.state.get(p)
                    if state:
                        state["momentum_buffer"] = state["momentum_buffer"].to(torch.int8)

    def batches(self, params):
        return matrix_batches(params) if self.batched else ([p] for p in params)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if not group["params"]:
                continue
            fp32 = group.get("muon_orthogonalization_precision") == "fp32"
            with full_precision(group["params"][0].device) if fp32 else nullcontext():
                for batch in self.batches(p for p in group["params"] if p.grad is not None):
                    self._update(batch, group)
        return loss

    def _update(self, tensors, options):
        rows, cols = tensors[0].shape
        lr = options["lr"]
        momentum = options["momentum"]
        velocity, scales = [], []
        quantized = options.get("muon_momentum_precision") == "int8"
        for p in tensors:
            state = self.state[p]
            if "momentum_buffer" not in state:
                if quantized:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.int8)
                    state["momentum_scale"] = p.new_zeros(muon_blocks(p.numel()), dtype=torch.float32)
                else:
                    state["momentum_buffer"] = torch.zeros_like(p)
            velocity.append(state["momentum_buffer"])
            if quantized:
                scales.append(state["momentum_scale"])
        plan = self.kernel_plan
        fused = plan is not None and plan.eligible(tensors, velocity, options, scales)
        if fused:
            direction = plan.direction(tensors, velocity, options, scales)
        else:
            grads = torch.stack([p.grad for p in tensors])
            buffer = torch.stack(velocity)
            if quantized:
                buffer = dequantize(buffer, torch.stack(scales))
            buffer.lerp_(grads, 1 - momentum)
            if quantized:
                codes, factors = quantize(buffer)
                torch._foreach_copy_(velocity, codes.unbind())
                torch._foreach_copy_(scales, factors.unbind())
                del codes, factors
            else:
                torch._foreach_copy_(velocity, buffer.unbind())
            direction = grads.lerp_(buffer, momentum) if options["nesterov"] else buffer
            del grads, buffer
        # Left Gram matrix on the shorter dimension. Every matrix has its own norm.
        dtype = torch.float32 if options.get("muon_orthogonalization_precision") == "fp32" else torch.bfloat16
        x = (direction if rows <= cols else direction.mT).to(dtype)
        del direction
        x.div_(torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp_min_(options["eps"]))
        a, b, c = options["ns_coefficients"]
        for _ in range(options["ns_steps"]):
            g = torch.bmm(x, x.mT)
            x = torch.baddbmm(x, torch.baddbmm(g, g, g, beta=b, alpha=c), x, beta=a)
        factor = (0.2 * math.sqrt(max(rows, cols)) if options["adjust_lr_fn"] == "match_rms_adamw"
                  else math.sqrt(max(1., rows / cols)))
        decay = 1 - lr * options["weight_decay"]
        delta = x if rows <= cols else x.mT
        if fused:
            plan.apply(tensors, delta, decay, -lr * factor)
        else:
            torch._foreach_mul_(tensors, decay)
            torch._foreach_add_(tensors, delta.to(tensors[0].dtype).unbind(), alpha=-lr * factor)

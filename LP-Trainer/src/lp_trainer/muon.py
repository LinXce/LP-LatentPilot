"""Shape-batched Muon for dense 2-D adapter parameters, with bounded workspaces."""

import math
from collections import defaultdict

import torch

from .components.memory import UPDATE_BATCH_BYTES


def matrix_batches(params):
    matrices = defaultdict(list)
    for p in params:
        matrices[p.shape, p.device, p.dtype].append(p)
    for (shape, _, _), group_params in matrices.items():
        # A few MiB per stacked buffer, independent of the total number of layers.
        limit = max(1, UPDATE_BATCH_BYTES // (4 * shape.numel()))
        for start in range(0, len(group_params), limit):
            yield group_params[start:start+limit]


class MatrixMuon(torch.optim.Muon):
    """Store optimizer state with torch.optim.Muon's names for unbatched restores."""

    kernel_plan = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for batch in matrix_batches(p for p in group["params"] if p.grad is not None):
                self._update(batch, group)
        return loss

    def _update(self, tensors, options):
        rows, cols = tensors[0].shape
        lr = options["lr"]
        momentum = options["momentum"]
        velocity = []
        for p in tensors:
            if "momentum_buffer" not in self.state[p]:
                self.state[p]["momentum_buffer"] = torch.zeros_like(p)
            velocity.append(self.state[p]["momentum_buffer"])
        plan = self.kernel_plan
        fused = plan is not None and plan.eligible(tensors, velocity, options)
        if fused:
            direction = plan.direction(tensors, velocity, options)
        else:
            grads = torch.stack([p.grad for p in tensors])
            buffer = torch.stack(velocity).lerp_(grads, 1 - momentum)
            torch._foreach_copy_(velocity, buffer.unbind())
            direction = grads.lerp_(buffer, momentum) if options["nesterov"] else buffer
            del grads, buffer
        # Left Gram matrix on the shorter dimension. Every matrix has its own norm.
        x = (direction if rows <= cols else direction.mT).bfloat16()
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

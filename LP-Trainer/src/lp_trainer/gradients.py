"""Optional small projection summaries. Nothing is cloned from the full trainable state."""

import math

import torch

from .files import UserError


def _layer(name):
    parts = name.split(".")
    return int(parts[1]) if len(parts) >= 2 and parts[0] in {"layers", "blocks", "transformer_blocks"} and parts[1].isdigit() else -1


class Gradients:
    """Capture pre-clipping gradient norms and the signed norm change after optimizer.step."""

    def __init__(self, params, top_k):
        self.items = list(params.items())
        self.top_k = top_k

    @torch.no_grad()
    def before(self, *, parked=None, norms=None):
        params = [p for _, p in self.items]
        grads = [p.grad if parked is None else parked.get(p) for p in params]
        if any(g is None for g in grads):
            raise UserError("梯度监控发现目标投影没有梯度")
        self.weight_norm = torch.stack(torch._foreach_norm(params, 2))
        self.grad_norm = torch.stack(torch._foreach_norm(grads, 2) if norms is None else [norms[p] for p in params])
        self.channels = None
        if not self.top_k:
            return
        channels, self.projections = [], []
        for (name, param), grad in zip(self.items, grads, strict=True):
            if grad.ndim != 2 or not name.endswith(".down"):
                continue
            # In memory-first mode only this one down matrix needs staging.
            channel_norms = torch.linalg.vector_norm(grad.to(param.device, non_blocking=True), dim=0)
            value, col = channel_norms.max(dim=0)
            rms = torch.linalg.vector_norm(channel_norms) / math.sqrt(grad.size(1))
            channels.append(torch.stack((value / rms.clamp_min(1e-30), col.float(), value)))
            self.projections.append(name.rsplit(".", 1)[0])
        if channels:
            rows = torch.stack(channels)
            top = rows[:, 0].topk(min(self.top_k, len(channels))).indices
            self.channels = torch.cat((top[:, None], rows.index_select(0, top)), dim=1)

    @torch.no_grad()
    def after(self):
        now = torch.stack(torch._foreach_norm([p for _, p in self.items], 2))
        values = torch.stack((self.grad_norm, self.weight_norm, now), dim=1).cpu().tolist()
        layers = {}
        for (name, _), (grad, prev, weight) in zip(self.items, values, strict=True):
            key = _layer(name)
            g, b, w = layers.get(key, (0., 0., 0.))
            layers[key] = (math.hypot(g, grad), math.hypot(b, prev), math.hypot(w, weight))
        top = []
        if self.channels is not None:
            for idx, ratio, column, norm in self.channels.cpu().tolist():
                if norm:
                    top.append(dict(projection=self.projections[int(idx)], channel=int(column),
                                    norm=norm, ratio=ratio))
        if not all(math.isfinite(v) for row in layers.values() for v in row):
            raise UserError("梯度或训练权重范数出现非有限值")
        return dict(layers=[dict(layer=i, grad=g, weight=w, change=w - b) for i, (g, b, w) in sorted(layers.items())],
                    channels=top)

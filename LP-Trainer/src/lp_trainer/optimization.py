"""Optimizer and adapter moving average. No optimizer implementation is pickled."""

from contextlib import contextmanager

import torch


class Lion(torch.optim.Optimizer):
    """Sign-based update with one FP32 momentum tensor per FP32 adapter parameter."""

    def __init__(self, parameters, lr, weight_decay, betas=(0.9, 0.99)):
        super().__init__(parameters, dict(lr=lr, weight_decay=weight_decay, betas=betas))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, decay = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = torch.tensor(0., dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(p)
                momentum = state["exp_avg"]
                p.mul_(1 - lr * decay)
                direction = momentum.lerp(p.grad, 1 - beta1)
                p.add_(direction.sign_(), alpha=-lr)
                momentum.lerp_(p.grad, 1 - beta2)
                state["step"].add_(1)
        return loss


def make_optimizer(parameters, args, *, fused=False):
    kw = {"lr": args["learning_rate"], "weight_decay": args["weight_decay"]}
    kind = args["optimizer"]
    if kind == "muon":
        from .muon import MatrixMuon
        cls = MatrixMuon if args.get("muon_batch", True) else torch.optim.Muon
        return cls(parameters, **kw, eps=args.get("eps") or 1e-7,
                   momentum=args.get("momentum", 0.95), nesterov=args.get("nesterov", True),
                   ns_steps=args.get("ns_steps", 5),
                   adjust_lr_fn=args.get("adjust_lr_fn", "match_rms_adamw"))
    beta2 = args.get("beta2", -1)
    if beta2 == -1:
        beta2 = 0.99 if kind == "lion" else 0.999
    kw["betas"] = (args.get("beta1", 0.9), beta2)
    if kind == "lion":
        return Lion(parameters, **kw)
    return torch.optim.AdamW(parameters, **kw, eps=args.get("eps") or 1e-8, foreach=False, fused=fused)


class Average:
    """EMA seeded from the first completed update. CPU shadow by default."""

    def __init__(self, args, target, device, *, accelerated=False):
        self.enabled = args["ema_window"] > 0
        self.rate = 1. / max(1., args["ema_window"] * target)
        self.device = device if args["ema_device"] == "device" else torch.device("cpu")
        self._shadow = {}
        self.fast = accelerated and device.type == "cuda"
        self.source = device
        self.transfer = None

    @property
    def shadow(self):
        # Sampling, save and restore must observe the latest complete step.
        if self.transfer is not None and self.transfer.pending is not None:
            self.finish()
        return self._shadow

    @shadow.setter
    def shadow(self, value):
        self.finish()
        self._shadow = value

    @torch.no_grad()
    def finish(self, *, during_forward=False):
        if self.transfer is not None:
            self.transfer.finish(during_forward=during_forward)

    @torch.no_grad()
    def update(self, params, *, defer=False):
        if not self.enabled:
            return
        shadow = self.shadow
        if not shadow:
            self.shadow = {key: p.detach().to(self.device, copy=True) for key, p in params.items()}
            return
        if self.fast:
            if self.device.type == "cuda" and hasattr(torch, "_foreach_lerp_"):
                torch._foreach_lerp_([shadow[k] for k in params], list(params.values()), self.rate)
                return
            if self.device.type == "cpu":
                from .kernels.ema import build

                if self.transfer is None:
                    self.transfer = build(params, self.source)
                if self.transfer is not None:
                    if defer:
                        self.transfer.defer(params, shadow, self.rate)
                    else:
                        self.transfer.update(params, shadow, self.rate)
                    return
            self.fast = False
        for key, p in params.items():
            shadow[key].lerp_(p.detach().to(self.device), self.rate)

    @contextmanager
    def for_sampling(self, params, active):
        if not active or not (shadow := self.shadow):
            yield
            return
        originals = {}
        try:
            with torch.no_grad():
                for key, param in params.items():
                    originals[key] = param.detach().to("cpu", copy=True)
                    param.copy_(shadow[key])
            yield
        finally:
            with torch.no_grad():
                for key, saved in originals.items():
                    params[key].copy_(saved)

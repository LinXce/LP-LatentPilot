"""Single-device Prodigy with decoupled decay, one shared estimator and optional host paging."""

import math

import torch

from .files import UserError
from .optimizer_spec import PRODIGY_D0


class Prodigy(torch.optim.Optimizer):
    """Estimate D over the entire update, including all LoRA learning-rate groups.

    With unrestricted growth only the running maximum of D is needed. Keep it
    outside param_groups so paging, grouping and checkpoint comparison cannot
    duplicate the estimator. See https://arxiv.org/abs/2306.06101.
    """

    def __init__(self, parameters, *, lr, weight_decay, betas, eps, d_coef, bias_correction, safeguard_warmup):
        super().__init__(parameters, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps,
                                          d_coef=d_coef, bias_correction=bias_correction,
                                          safeguard_warmup=safeguard_warmup))
        self.progress = {"updates": 0, "d": PRODIGY_D0, "numerator": 0.}

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.step_pages((group, group["params"]) for group in self.param_groups)
        return loss

    @torch.no_grad()
    def step_pages(self, pages):
        opts = self.param_groups[0]
        b1, b2 = opts["betas"]
        decay = math.sqrt(b2)
        d = self.progress["d"]
        k = self.progress["updates"] + 1
        correction = math.sqrt(1 - b2 ** k) / (1 - b1 ** k) if opts["bias_correction"] else 1.
        updates, dots, norms = [], [], []
        for group, batch in pages:
            rate = d * group["lr"] * correction
            contribution = d / PRODIGY_D0 * (d if group["safeguard_warmup"] else rate)
            for p in batch:
                grad = p.grad
                if grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state.update(p0=p.detach().clone(), s=torch.zeros_like(p),
                                 exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                if not rate:
                    continue
                dots.append(torch.dot(grad.flatten(), (state["p0"] - p).flatten()))
                trend = state["s"].mul_(decay).add_(grad, alpha=contribution)
                norms.append(trend.abs().sum())
                if b1:
                    state["exp_avg"].mul_(b1).add_(grad, alpha=d * (1 - b1))
                else:
                    state["exp_avg"].copy_(grad)
                state["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=d * d * (1 - b2))
                updates.append((p, rate, group["weight_decay"]))

        if not updates:
            return
        # One device synchronization for global statistics, independent of page count.
        products, magnitudes = torch.stack((torch.stack(dots), torch.stack(norms))).tolist()
        # Match the reference's parameter-order accumulation (Python's sum
        # may compensate rounding differently across interpreter versions).
        delta = denominator = 0.
        for (_, rate, _), dot, magnitude in zip(updates, products, magnitudes, strict=True):
            delta += d / PRODIGY_D0 * rate * dot
            denominator += magnitude
        if not denominator:
            return
        numerator = decay * self.progress["numerator"] + delta
        estimate = opts["d_coef"] * numerator / denominator
        if not all(map(math.isfinite, (estimate, numerator, denominator))):
            raise UserError("Prodigy 步长估计出现非有限值，请检查学习率和梯度")
        updated_d = max(d, estimate)
        self.progress.update(d=updated_d, numerator=numerator, updates=k)
        # In paged mode the gradient, initial weight and trend can stay on CPU.
        # Only the two moment buffers are needed, one parameter at a time.
        for p, rate, weight_decay in updates:
            state = self.state[p]
            scale = state["exp_avg_sq"].to(p.device).sqrt().add_(updated_d * opts["eps"])
            if weight_decay:
                p.add_(p, alpha=-rate * weight_decay)
            p.addcdiv_(state["exp_avg"].to(p.device), scale, value=-rate if b1 else -rate * updated_d)

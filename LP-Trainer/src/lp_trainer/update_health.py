"""Sparse, bounded update checks. No model copies, no hooks and no RNG draws."""

import torch

from .files import UserError


class UpdateHealth:
    def __init__(self, emit):
        self.emit = emit
        self.zero = self.same = self.checks = self.changed = 0
        self.zero_max = self.same_max = 0
        self.next_at = 1
        self.examples = ()
        self.previous = None

    def stage(self, params, first):
        self.zero = self.same = 0
        self.next_at = first
        # Cover the first and last active projections and several matrix roles.
        # Views share storage and are refreshed after every stage transition.
        values = tuple(params.values())
        n = len(values)
        indices = set(range(min(4, n))) | {n // 3, 2 * n // 3, n - 2, n - 1}
        examples = []
        for i in sorted(indices):
            if i < 0 or i >= n:
                continue
            p = values[i].detach()
            if not p.numel():
                continue
            flat = p.view(-1) if p.is_contiguous() else p[(0,) * (p.ndim - 1)]
            examples.append(flat[::max(1, flat.numel() // 128)][:128])
        self.examples = tuple(examples)
        self.previous = None

    def before(self, step, rate):
        if rate > 0 and step >= self.next_at and self.examples:
            self.previous = torch.cat(self.examples)

    def after(self, step, norm):
        self.zero = self.zero + 1 if norm == 0 else 0
        self.zero_max = max(self.zero_max, self.zero)
        if self.zero == 3:
            self.emit("warning", step=step, message="连续 3 步梯度为零。请核对训练层、损失倍率、蒙版和数据。")
        if self.previous is None or not norm:
            self.previous = None
            self.same = 0
            return
        current = torch.cat(self.examples)
        # The normal path checks the first update and then one per 128 steps.
        # Only a failed spot check prompts consecutive observations.
        valid, changed = torch.stack((current.isfinite().all(), current.ne(self.previous).any())).tolist()
        self.previous = None
        if not valid:
            raise UserError("更新后抽查到非有限训练参数，请降低学习率或提高训练精度")
        self.checks += 1
        self.changed += int(changed)
        self.same = 0 if changed else self.same + 1
        self.same_max = max(self.same_max, self.same)
        if self.same == 3:
            self.emit("warning", step=step,
                      message="连续 3 步有梯度，但抽查的参数未变化。请核对学习率、分层倍率和训练精度。")
        self.next_at = step + (1 if 0 < self.same < 3 else 128)

    def summary(self):
        return {"zero_grad_streak": self.zero_max, "unchanged_streak": self.same_max,
                "update_checks": self.checks, "update_changes": self.changed}

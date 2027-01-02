"""Independent checkpoint boundaries for MOSS gates, QKV and O projections.

A layout is a per-microbatch value, never a mutation of a pending backward.
The estimator uses the same byte costs as the runtime, without importing torch.
"""
from functools import lru_cache
from typing import NamedTuple

from .replay import ReplayBudget, projection_bytes


class SplitLayout(NamedTuple):
    gates: int
    qkv: int
    output: int
    size: int

    @property
    def projections(self):
        return min(self.qkv, self.output)

    @property
    def avoided(self):
        # Saved dot products in units of a 1024-column projection.
        return 16 * self.gates + 9 * self.qkv + 3 * self.output


_EMPTY = SplitLayout(0, 0, 0, 0)


@lru_cache(maxsize=384)
def _choose(depth, spare, gate, qkv, output, policy):
    """Bounded integer search. Only one O count can win per (gate, QKV)."""
    best = None
    layout = _EMPTY
    for gates in range(min(spare // gate, depth) + 1):
        after_gates = spare - gates * gate
        for triples in range(min(after_gates // qkv, depth) + 1):
            available = after_gates - triples * qkv
            outputs = min(available // output, depth)
            cost = spare - available + outputs * output
            trial = SplitLayout(gates, triples, outputs, cost)
            # Attention capture also avoids the shared activation encoder.
            # Break ties in favor of complete boundaries and less live storage.
            value = (trial.avoided, trial.projections, -cost)
            if policy == "qkv":
                value = (triples, outputs, *value)
            if best is None or value > best:
                best, layout = value, trial
    return layout


class ProjectionBudget(ReplayBudget):
    def __init__(self, *args, policy, **kwargs):
        self.policy = policy
        self.qkv = self.output = self.active = 0
        super().__init__(*args, **kwargs)

    def _fit(self, rows, padded, budget, *, reduced=False, multiple=None):
        fixed = self._fixed(rows, padded)
        if fixed > budget or rows <= 0:
            return _EMPTY
        # The gate kernel may round the backing allocation to peak rows.
        capacity = self.peak_rows if rows <= self.peak_rows <= rows + rows // 8 else rows
        gate = 2 * capacity * self.channels
        multi = self.multiple if multiple is None else multiple
        group = projection_bytes(rows, padded, self.width, self.rank, self.factor,
                                 compact=self.compact, multiple=multi, segmented=self.segmented)
        # The output projection owns its cropped SDPA input and its adapter.
        # Price the additional contiguous copy for packed/cropped multibatches.
        from .lokr_cache import projection_elements
        adapter = (self.rank * (rows + 2 * self.width) if self.factor == 1 else
                   projection_elements(rows, self.width, self.rank, self.factor))
        copy = rows if multi and (padded > rows or self.segmented) else 0
        output = 2 * ((padded + copy) * self.width + adapter)
        qkv = group - output
        # A partial boundary can retain another residual-width checkpoint
        # input even when the final projection is the only retained operation.
        extra = 2 * rows * self.width
        plan = _choose(self.depth, budget - fixed, gate, qkv + extra, output + extra, self.policy)
        return plan._replace(size=fixed + plan.size)

    def select(self, rows, padded, *, batch=None):
        self.batches += 1
        if rows > self.peak_rows or padded > self.peak_padded:
            self.oversize += 1
            return _EMPTY
        tier = self.full if self.level == 2 else self.reduced
        if not self.level or not tier.size:
            self.disabled += 1
            return _EMPTY
        multiple = self.multiple if batch is None else batch > 1
        budget = tier.size
        if batch is not None and batch < self.items:
            delta = self._fixed(self.peak_rows, self.peak_padded) - self._fixed(rows, padded)
            budget -= max(0, delta)
        layout = (tier if (rows, padded, multiple) == (self.peak_rows, self.peak_padded, self.multiple)
                  else self._fit(rows, padded, budget, multiple=multiple))
        if not layout.size:
            self.disabled += 1
            return _EMPTY
        self.active += 1
        self.gates += layout.gates
        self.qkv += layout.qkv
        self.output += layout.output
        self.projections += layout.projections
        self.peak = max(self.peak, layout.size)
        return layout

    def boundary(self, position, layout, block, sequence):
        qkv, output = position < layout.qkv, position < layout.output
        if qkv and self.compact:
            from ...models.moss_ffn import compact_qkv
            if not compact_qkv(block, sequence):
                self.qkv -= 1
                self.projections -= int(output)
                self.rejected_groups += 1
                qkv = False
        return qkv, output

    def summary(self):
        return dict(super().summary(), policy=self.policy, used=self.active, calls=self.batches,
                    cached_qkv=self.qkv, cached_output=self.output,
                    expected_replays=self.active * self.depth * 5 - self.gates - 3*self.qkv - self.output)


def placement_value(layout, retained_bytes, depth, count, first, policy):
    """Compare actual cache utility with transfer volume, respecting any offload floor.

    Each prefix weight is read once. Blocks beyond the first trainable layer
    are also read in reverse. This model is only a candidate, not measured time.
    """
    copies = count + max(0, count - first)
    if not layout.size:
        return (0, retained_bytes, -copies)
    # One complete set of attention and FFN tail results avoids two large
    # recomputations even in a zero-gate configuration.
    saved = depth * 8 + layout.avoided
    score = saved * 16 - copies * (72 if policy == "resident" else 1)
    return (1, score, -copies)

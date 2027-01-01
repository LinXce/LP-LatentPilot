"""Byte-bounded, shape-specific checkpoint choices for dense MOSS training."""
from typing import NamedTuple

from .lokr_cache import ffn_elements, projection_elements


class Layout(NamedTuple):
    gates: int
    projections: int
    size: int


def fixed_bytes(depth, rows, attention, width, channels, rank, factor):
    # The down projection is outside the checkpoint even when its gate is not.
    return depth * (attention + 2 * ffn_elements(rows, width, channels, rank, factor))


def projection_bytes(rows, padded, width, rank, factor, *, compact=False, multiple=False, segmented=False):
    # Retain Q/K/V and the FFN residual. The regular path also keeps the
    # normalized input. The cropped SDPA view may still own the padded rows.
    adapter = rank * (rows + 2 * width)
    if factor != 1:
        # Both sides of the LoKr W1 mix, cast W1 and the two W2 projections.
        adapter = projection_elements(rows, width, rank, factor)
    # SDPA holds the padded output. Folding a cropped batch into the O
    # reduction can also retain a contiguous copy for its weight gradient.
    # Joining independent attention results owns this copy even at exact
    # 64-row boundaries, where dense attention could otherwise use a view.
    copies = (3 if compact else 4) + int(multiple and (padded > rows or segmented))
    return 2 * ((copies * rows + padded) * width + 4 * adapter)


class ReplayBudget:
    """Use only the previous cache allowance. No device reads on the hot path.

    One gate eliminates a 3072 x 16384 projection. An attention group eliminates
    four 3072 x 3072 projections. Compare the saved dense multiply-adds over all
    feasible splits. Per-token work is constant within one microbatch.
    """

    def __init__(self, plan, dit, depth, rank, factor, limit, *, compact=False):
        self.width, self.channels = dit["dim"], 2 * dit["ffn_dim"]
        self.attention = 2 * self.width + 4 * dit["num_heads"]
        self.depth, self.rank, self.factor = depth, rank, factor
        self.compact = compact
        self.items = plan.get("microbatch_items", 1)
        self.multiple = self.items > 1
        self.segmented = plan.get("segmented_attention", False)
        rows = self.peak_rows = plan["microbatch_token_rows"]
        padded = self.peak_padded = plan.get("attention_rows", rows)
        self.level = 2
        self.full = self._fit(rows, padded, limit)
        fixed = self._fixed(rows, padded)
        # Split the variable part, keeping both expensive operator groups in
        # the reduced tier. Releasing everything is still an emergency option.
        self.reduced = self._fit(rows, padded, (self.full.size + fixed) // 2, reduced=True)
        self.batches = self.gates = self.projections = self.peak = self.oversize = 0
        self.disabled = self.rejected_groups = 0

    def _fixed(self, rows, padded):
        return fixed_bytes(self.depth, rows, self.attention * padded, self.width,
                           self.channels, self.rank, self.factor)

    def _fit(self, rows, padded, budget, *, reduced=False, multiple=None):
        fixed = self._fixed(rows, padded)
        # The INT8 epilogue can round a gate up to its planned capacity. Other
        # buckets allocate their actual row count. Account for the backing store.
        capacity = self.peak_rows if rows <= self.peak_rows <= rows + rows // 8 else rows
        gate = 2 * capacity * self.channels
        group = projection_bytes(rows, padded, self.width, self.rank, self.factor, compact=self.compact,
                                 multiple=self.multiple if multiple is None else multiple, segmented=self.segmented)
        spare = budget - fixed
        first = min(self.depth, max(0, spare // gate))
        # Try smaller gates too. Under pressure reserve a fair share of the
        # Q/K/V/O groups to avoid replaying every attention projection at once.
        minimum = min(self.full.projections // 2, max(0, (spare - gate) // group)) if reduced else 0
        best = (0, 0)
        result = Layout(0, 0, fixed)
        for gates in range(first, 0, -1):
            groups = min(self.depth, (spare - gates * gate) // group)
            if groups < minimum:
                continue
            cost = fixed + gates * gate + groups * group
            score = gates * self.channels + groups * 4 * self.width, -cost
            if score > best:
                best = score
                result = Layout(gates, groups, cost)
        return result

    def select(self, rows, padded, *, batch=None):
        self.batches += 1
        if rows > self.peak_rows or padded > self.peak_padded:
            self.oversize += 1
            return Layout(0, 0, 0)
        tier = self.full if self.level == 2 else self.reduced
        if not self.level or not tier.gates:
            self.disabled += 1
            return Layout(0, 0, 0)
        multiple = self.multiple if batch is None else batch > 1
        budget = tier.size
        # A shorter tail needs smaller attention tensors. Their GPU allocator
        # blocks cannot reliably be reused for the wide FFN gates. Preserve
        # the same variable allowance when switching between batch sizes.
        if batch is not None and batch < self.items:
            saved = self._fixed(self.peak_rows, self.peak_padded) - self._fixed(rows, padded)
            budget -= max(0, saved)
        layout = tier if (rows, padded, multiple) == (self.peak_rows, self.peak_padded, self.multiple) else self._fit(
            rows, padded, budget, reduced=self.level == 1, multiple=multiple)
        self.gates += layout.gates
        self.projections += layout.projections
        self.peak = max(self.peak, layout.size)
        return layout

    def retain_group(self, block, sequence):
        if not self.compact:
            return True
        # A hook can be registered after model setup. Never keep a larger
        # non-packed normalized input on a compact allowance.
        from ...models.moss_ffn import compact_qkv

        if compact_qkv(block, sequence):
            return True
        self.projections -= 1
        self.rejected_groups += 1
        return False

    def summary(self):
        # An ordinary full-block checkpoint can also replay the down
        # projection. Its counts do not belong in this split-FFN estimate.
        blocks = self.depth * (self.batches - self.disabled - self.oversize)
        return dict(microbatches=self.batches, compact_qkv=self.compact, oversize=self.oversize,
                    disabled=self.disabled, rejected_groups=self.rejected_groups,
                    cached_gates=self.gates, cached_qkvo=self.projections,
                    expected_replays=blocks - self.gates + 4 * (blocks - self.projections),
                    planned_peak_bytes=self.peak, ceiling_bytes=self.full.size)

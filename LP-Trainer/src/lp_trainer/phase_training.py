"""Switch active adapter parameters only at completed optimizer boundaries."""

from .files import UserError
from .phases import stage_updates, window


class StageTraining:
    def __init__(self, stages, adapter, factory):
        self.stages = stages
        self.masks = adapter.stage_masks
        self.params = adapter.params
        self.groups = getattr(adapter, "optimizer_groups", None)
        self.factory = factory
        self.current = None
        self.active = {}
        self.inherited = 0

    def counts(self, step):
        return stage_updates(self.stages, self.masks, self.params, step)

    def progress(self, step):
        row = self.current
        return dict(stage_index=row["index"], stage_count=len(self.stages),
                    stage_step=step + 1 - row["start"], stage_steps=row["steps"],
                    stage_trainable=self.trainable, stage_inherited=self.inherited)

    def enter(self, step, previous=None):
        row = window(self.stages, step)
        mask = self.masks[row["index"] - 1]
        active = {}
        for key, p in self.params.items():
            p.grad = None
            p.requires_grad_(key.rpartition(".")[0] in mask)
            if p.requires_grad:
                active[key] = p
        if not active:
            raise UserError(f"第 {row['index']} 个阶段没有可更新的参数")
        if self.groups:
            groups = []
            for group in self.groups:
                if params := [p for p in group["params"] if p.requires_grad]:
                    groups.append({**group, "params": params})
        else:
            groups = active.values()
        optimizer = self.factory(groups)
        if previous is not None and row["stage_optimizer"] == "inherit":
            # Shape, storage precision and optimizer family are fixed for the
            # entire session. Discard slots of any projection leaving the set.
            for p in active.values():
                if p in previous.state:
                    optimizer.state[p] = previous.state[p]
            if hasattr(previous, "progress"):
                optimizer.progress = dict(previous.progress)
        self.inherited = (sum(1 for n in active if n.rpartition(".")[0] in self.masks[row["index"] - 2])
                          if row["stage_optimizer"] == "inherit" else 0)
        self.current, self.active = row, active
        self.trainable = sum(p.numel() for p in active.values())
        return optimizer

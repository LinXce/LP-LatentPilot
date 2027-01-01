"""One training cursor, with independently scheduled windows and projection masks.

No tensor allocation here. Validation, the training process and resume checks all
derive the active set from the same ordered graph and verified base model layout.
"""

from .components.adapters import PROJECTION_METHODS
from .components.projection_policy import selected_projections, validate_blocks
from .files import UserError

MAX_STAGES = 32
SCOPE = ("blocks", "targets", "projections")
TRAINING = ("max_steps", "max_epochs", "learning_rate", "schedule", "warmup_steps", "warmup_ratio",
            "stage_optimizer")


def field_name(key, method):
    return f"{method if key in SCOPE else 'training'}.{key}"


def validate_stages(rows, selected, fields):
    from .config_fields import parse_value

    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_STAGES:
        raise UserError(f"training.stages 需要 1～{MAX_STAGES} 个阶段")
    spec = selected.model.projection_schema()
    if not spec or selected.adapter.id not in PROJECTION_METHODS:
        raise UserError("该底模或微调算法不支持分阶段训练")
    result = []
    for i, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise UserError("需要一组阶段参数")
            stage = {}
            for key, value in row.items():
                full = field_name(key, selected.adapter.id)
                if key not in TRAINING + SCOPE or full not in fields:
                    raise UserError(f"不支持的配置项 {key}")
                stage[key] = parse_value(full, fields[full], value)
            if "max_steps" in stage and "max_epochs" in stage:
                raise UserError("max_steps 与 max_epochs 只能选择一个")
            if "max_epochs" in stage and not stage["max_epochs"]:
                raise UserError("max_epochs 应大于 0")
            if "max_steps" not in stage and "max_epochs" not in stage:
                stage["max_steps"] = fields["training.max_steps"].default
            if stage.get("warmup_ratio") and stage.get("warmup_steps"):
                raise UserError("warmup_steps 与 warmup_ratio 不能同时大于 0")
            validate_blocks(stage.get("blocks", []), spec["depth"], "blocks")
            selected_projections(spec["targets"], stage.get("targets", "all"), stage.get("projections", []))
            result.append(stage)
        except UserError as exc:
            raise UserError(f"training.stages 第 {i} 段 {exc}") from exc
    return result


def settings(args, row):
    """Inherit the optimizer schedule unless explicitly overridden for this stage."""
    merged = {**args, **row}
    if "warmup_steps" in row or "warmup_ratio" in row:
        merged.update(warmup_steps=row.get("warmup_steps", 0), warmup_ratio=row.get("warmup_ratio", 0.))
    if merged.get("schedule") == "constant":
        merged.update(hold_steps=0, min_lr_ratio=0.)
    return merged


def timeline(args, per_epoch, *, extra=None):
    from .plan import check_schedule

    result, end = [], 0
    rows = args["stages"]
    for i, row in enumerate(rows, 1):
        start = end
        length = row["max_epochs"] * per_epoch if row.get("max_epochs") else row["max_steps"]
        if i == len(rows):
            length += args.get("extra_steps", 0) if extra is None else extra
        end += length
        merged = settings(args, row)
        try:
            warmup = check_schedule(merged, length)
        except UserError as exc:
            raise UserError(f"training.stages 第 {i} 段 {exc}") from exc
        result.append(dict(index=i, start=start + 1, end=end, steps=length, warmup_steps=warmup,
                           learning_rate=merged["learning_rate"], schedule=merged["schedule"],
                           stage_optimizer=merged.get("stage_optimizer", "restart") if i > 1 else "restart",
                           targets=row.get("targets", "all"), projections=row.get("projections", []),
                           blocks=row.get("blocks", [])))
    return result


def window(stages, step):
    for entry in stages:
        if entry["start"] <= step <= entry["end"]:
            return entry
    raise UserError(f"第 {step} 步不在阶段计划内")


def scopes(args, layout):
    """Stages narrow the existing adapter. Unselected weights stay in the forward pass."""
    policy = getattr(layout, "policy", None)
    if policy is None:
        raise UserError("当前底模缺少阶段训练所需的投影信息")
    result = []
    for i, row in enumerate(args["stages"], 1):
        try:
            blocks = row.get("blocks", [])
            validate_blocks(blocks, policy.depth, "blocks")
            names = selected_projections(policy.targets, row.get("targets", "all"), row.get("projections", []))
            active = {policy._key(b, n) for b in blocks or range(policy.depth) for n in names}
            if not blocks and row.get("targets", "all") == "all":
                active.update(layout)  # Includes shared time modulation when present.
            active.intersection_update(layout)
            if not active:
                raise UserError("训练范围与上游微调算法没有交集，请检查层号与投影")
            inherit = row.get("stage_optimizer", args.get("stage_optimizer")) == "inherit"
            if result and inherit and args["optimizer"] == "prodigy" and result[-1] != active:
                raise UserError("Prodigy 的全局估计量需要相同的训练范围，请选择重置优化器")
            result.append(frozenset(active))
        except UserError as exc:
            raise UserError(f"training.stages 第 {i} 段 {exc}") from exc
    return tuple(result)


def stage_updates(stages, masks, names, step):
    """Count consecutive updates of each active parameter since its last reset."""
    counts = {}
    for stage, active in zip(stages, masks, strict=True):
        if stage["stage_optimizer"] != "inherit":
            counts = {}
        length = min(step, stage["end"]) - stage["start"] + 1
        counts = {name: counts.get(name, 0) + length for name in names if name.rpartition(".")[0] in active}
        if step <= stage["end"]:
            return counts
    raise UserError("检查点超出阶段范围")

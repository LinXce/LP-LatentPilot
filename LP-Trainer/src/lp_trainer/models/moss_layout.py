"""MOSS projection names and input/output sizes shared by preflight and injection."""

from ..files import UserError

PROJECTIONS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
TARGETS = {"all": PROJECTIONS, "attention": PROJECTIONS[:4], "ffn": PROJECTIONS[4:],
           "qv": ("q", "v")}


def selected_projections(targets, custom):
    if targets == "custom":
        if (not custom or any(type(n) is not str or n not in PROJECTIONS for n in custom)
                or len(set(custom)) != len(custom)):
            raise UserError("projections 需要不重复的投影名，可选 " + ", ".join(PROJECTIONS))
        return tuple(n for n in PROJECTIONS if n in custom)
    if custom:
        raise UserError("projections 仅用于 targets = custom")
    if targets not in TARGETS:
        raise UserError("不支持的目标投影")
    return TARGETS[targets]


def projections(dit, targets, blocks, custom=()):
    depth = dit["num_layers"]
    if any(type(i) is not int or not 0 <= i < depth for i in blocks) or len(set(blocks)) != len(blocks):
        raise UserError(f"blocks 层号不能超出底模的 {depth} 层")
    d, f = dit["dim"], dit["ffn_dim"]
    sizes = {k: (d, d) for k in "qkvo"}
    sizes.update(ffn_up_gate=(d, 2 * f), ffn_down=(f, d))
    names = selected_projections(targets, custom)
    return {f"layers.{i}.proj.{name}": sizes[name]
            for i in (sorted(blocks) or range(depth)) for name in names}

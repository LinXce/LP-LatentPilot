"""MOSS projection names and input/output sizes shared by preflight and injection."""

from ..files import UserError

PROJECTIONS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
TARGETS = {"all": PROJECTIONS, "attention": PROJECTIONS[:4], "ffn": PROJECTIONS[4:],
           "qv": ("q", "v")}


def projections(dit, targets, blocks):
    depth = dit["num_layers"]
    if any(i >= depth for i in blocks):
        raise UserError(f"blocks 层号不能超出底模的 {depth} 层")
    d, f = dit["dim"], dit["ffn_dim"]
    sizes = {k: (d, d) for k in "qkvo"}
    sizes.update(ffn_up_gate=(d, 2 * f), ffn_down=(f, d))
    return {f"layers.{i}.proj.{name}": sizes[name]
            for i in (sorted(blocks) or range(depth)) for name in TARGETS[targets]}

"""MOSS projection names and input/output sizes shared by preflight and injection."""

from ..components.projection_policy import ProjectionPolicy
from ..components.projection_policy import selected_projections as select

PROJECTIONS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
# Zero-based joint-block input coordinates, specific to the unrotated Base checkpoint.
SPLIT_SHAPE = (42, 3072, 8192)
SPLIT_CHANNELS = (42, 1356)
SPLIT_LAYERS = range(35, 40)
TARGETS = {"all": PROJECTIONS, "attention": PROJECTIONS[:4], "ffn": PROJECTIONS[4:],
           "qv": ("q", "v")}


def selected_projections(targets, custom):
    return select(TARGETS, targets, custom)


def moss_policy(dit):
    d, f = dit["dim"], dit["ffn_dim"]
    sizes = {k: (d, d) for k in "qkvo"}
    sizes.update(ffn_up_gate=(d, 2 * f), ffn_down=(f, d))
    return ProjectionPolicy(dit["num_layers"], TARGETS, sizes, "layers.{i}.proj.{name}")


def projections(dit, targets, blocks, custom=()):
    options = {"targets": targets, "blocks": blocks, "projections": custom}
    return moss_policy(dit).layout(options, 0.)

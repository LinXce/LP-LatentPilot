"""Torch-free LoHa and butterfly OFT projection layouts and weight contracts."""

from ...files import UserError
from ..base import Field
from ..projection_policy import selected_projections
from ..rates import BLOCK_LR
from .base import DROPOUT_FIELDS, Adapter
from .weights import ProjectionExport, check_source


HADA = ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")
OFT = "oft_blocks"
LOHA_TILE_ELEMENTS = 2**20


def expand_pairs(cols, rows, rank):
    return rank * rank <= min(256, cols, rows)


def loha_shapes(cols, rows, options):
    rank = options["rank"]
    if not 1 <= rank <= min(rows, cols, 256):
        raise UserError(f"loha.rank 不得超过投影短边 {min(rows, cols)} 或 256")
    return {key: (rows, rank) if key.endswith("_a") else (rank, cols) for key in HADA}


def butterfly_shape(rows, block_size=0, stages=0):
    """Comfy uses [stages, groups, width, width] rotations of output channels."""
    if block_size and (block_size % 2 or not 2 <= block_size <= 64):
        raise UserError("boft.block_size 请选 0 或 2 到 64 之间的偶数")
    if not 0 <= stages <= 16:
        raise UserError("boft.stages 请选 0 到 16 之间的整数")
    for width in ((block_size,) if block_size else (8, 4, 2)):
        if rows % width:
            continue
        groups = rows // width
        # A shuffle at stage i spans 2**i consecutive groups.
        capacity = (groups & -groups).bit_length()
        if stages <= capacity:
            return stages or min(3, capacity), groups, width, width
    raise UserError(f"boft.block_size 和 boft.stages 不适配 {rows} 个输出通道，"
                    "输出维数须能被分块大小 × 2^(级数-1) 整除，可设为 0 自动选择")


def matrix_shape(shape):
    # Optimizers (notably Muon) operate on matrices. Only the file and the
    # butterfly transform use the four-dimensional view.
    if len(shape) == 4:
        stages, groups, rows, width = shape
        return stages * groups * rows, width
    return shape


def working_set(cfg, policy, tokens, element):
    """Extra retained tensors and largest transient in bytes, outside the base estimate."""
    method = cfg.get("components", {}).get("adapter")
    if method not in ("loha", "boft") or policy is None:
        return 0, 0
    options = cfg[method]
    size = {"fp32": 4, "bf16": 2}.get(cfg["training"].get("adapter_precision"), element)
    retained = peak = 0
    for name in selected_projections(policy.targets, options.get("targets", "all"), options.get("projections")):
        cols, rows = policy.sizes[name]
        if method == "boft":
            stages, _, width, _ = butterfly_shape(rows, options["block_size"], options["stages"])
            # One shuffled activation per stage. The FP32 solve also retains
            # its factorization and solution, even when the branch uses BF16.
            retained += stages * rows * (tokens * size + width * (8 + size))
            peak = max(peak, 2 * size * tokens * rows + 8 * stages * width * rows)
        else:
            rank = options["rank"]
            if options.get("dropout") or size != element:
                retained += tokens * cols * size
            if expand_pairs(cols, rows, rank):
                retained += rank * rank * (cols + rows + tokens) * size
            else:
                # Two factor products and their output gradient share a stripe.
                tile = min(rows * cols, max(cols, LOHA_TILE_ELEMENTS))
                peak = max(peak, 3 * tile * size + 4 * cols * (tokens + 2 * rank))
    if cfg["training"]["gradient_checkpointing"]:
        # During replay only one block's adapter graph is live at a time.
        return 0, peak + retained
    return retained * (len(options.get("blocks", ())) or policy.depth), peak


class Structured(Adapter):
    def check_source(self, path, model):
        check_source(path, model, self)

    def check_layout(self, options, layout, weights):
        self.validate_options(options, set())
        spec = self.projection_export(options, layout)
        if weights:
            spec.check(weights)

    def projection_export(self, options, layout):
        shapes = {name: self.shapes(*dims, options) for name, dims in layout.items()}
        names = {name: name for name in next(iter(shapes.values()), {})}
        alpha = options["constraint"] if self.id == "boft" else options["alpha"]
        return ProjectionExport(names, shapes, float(alpha), getattr(layout, "export_names", None))

    def parameter_shapes(self, options, layout):
        for dims in layout.values():
            for shape in self.shapes(*dims, options).values():
                yield matrix_shape(shape)

    def bind(self, run, backbone, layout, device):
        from ...methods.boft import BOFTLinear
        from ...methods.loha import LoHaLinear
        from ...methods.projections import ProjectionBinding

        linear = BOFTLinear if self.id == "boft" else LoHaLinear
        return ProjectionBinding(run, backbone, layout, device, linear)


class LoHa(Structured):
    shapes = staticmethod(loha_shapes)

    def fields(self):
        return {
            "block_lr": BLOCK_LR,
            "rank": Field(8, "LoHa 两组低秩矩阵各自的秩，不超过投影短边。秩越高，计算与显存开销越大。", (), 1, 256),
            "alpha": Field(8., "LoHa 的两组矩阵逐元素相乘后，按 Alpha / Rank 缩放。", (), 1e-6, 4096),
            "dropout": DROPOUT_FIELDS["dropout"],
            "module_dropout": DROPOUT_FIELDS["module_dropout"],
        }


class BOFT(Structured):
    def fields(self):
        return {
            "block_lr": BLOCK_LR,
            "block_size": Field(0, "每个正交旋转块的输出通道数。选 2 至 64 的偶数，0 按投影从 8、4、2 中自动选择。", (), 0, 64),
            "stages": Field(0, "蝶形旋转级数。输出维数须能被分块大小 × 2^(级数-1) 整除。0 自动选择最多 3 级。", (), 0, 16),
            "constraint": Field(0., "限制每个投影反对称矩阵的整体范数。0 不限制。导出时写入 Alpha，与 LoRA 的缩放含义不同。", (), 0, 4096),
        }

    def validate_options(self, options, explicit):
        if options["block_size"] % 2:
            raise UserError("boft.block_size 请选 0 或 2 到 64 之间的偶数")
        if 0 < options["constraint"] < 1e-6:
            raise UserError("boft.constraint 请设为 0 或至少 0.000001")

    @staticmethod
    def shapes(cols, rows, options):
        return {OFT: butterfly_shape(rows, options["block_size"], options["stages"])}


LOHA = LoHa("loha", "LoHa")
BUTTERFLY = BOFT("boft", "BOFT")

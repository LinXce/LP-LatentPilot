"""Static LoKr layout. The first Kronecker factor is a dense square matrix."""

from ...files import UserError
from ..base import Field
from .base import DROPOUT_FIELDS, Adapter
from .weights import ProjectionExport, check_source


def effective_alpha(options):
    return float(options["alpha"] or options["rank"] or 1)


def factor_shapes(cols, rows, options):
    rank = options["rank"]
    factor = options["factor"]
    if factor == 0:
        factor = next((n for n in range(8, 1, -1)
                       if cols % n == rows % n == 0 and min(cols, rows) // n >= rank), 0)
    if factor < 2 or cols % factor or rows % factor:
        raise UserError(f"lokr.factor 必须同时整除投影维度 {cols}×{rows}，请检查因子和 lokr.rank")
    inner_in, inner_out = cols // factor, rows // factor
    if rank > min(inner_in, inner_out):
        raise UserError(f"lokr.rank 超过分解后的投影维度 {inner_in}×{inner_out}")
    shapes = {"lokr_w1": (factor, factor)}
    if rank:
        shapes.update(lokr_w2_a=(inner_out, rank), lokr_w2_b=(rank, inner_in))
    else:
        shapes["lokr_w2"] = (inner_out, inner_in)
    return shapes


class LoKr(Adapter):
    def fields(self):
        return {
            "factor": Field(0, "首个方阵的边长，须同时整除输入和输出。0 自动选择 2 至 8 的最大可用因子",
                            minimum=0),
            "rank": Field(16, "第二矩阵的分解秩。0 使用完整第二矩阵，显存与文件大小可能增加", minimum=0),
            "alpha": Field(0.0, "分解模式按 alpha / rank 缩放。0 表示比例 1，完整模式请保持 0",
                           minimum=0, maximum=4096),
            **DROPOUT_FIELDS,
        }

    def validate_options(self, options, explicit):
        if options["factor"] == 1:
            raise UserError("lokr.factor 请选择 0 或大于等于 2 的公共因子")
        if options["rank"] == 0 and options["alpha"]:
            raise UserError("lokr.rank 为 0 时完整矩阵固定按比例 1 计算，请将 lokr.alpha 设为 0")
        if options["rank"] == 0 and options.get("rank_dropout"):
            raise UserError("lokr.rank_dropout 需要分解模式，请将 lokr.rank 设为正数")
        if 0 < options["alpha"] < 1e-6:
            raise UserError("lokr.alpha 请设为 0 或至少 0.000001")

    def check_source(self, path, model):
        check_source(path, model, self)

    def check_layout(self, options, layout, weights):
        self.validate_options(options, set())
        schema = self.projection_export(options, layout)
        if weights:
            schema.check(weights)

    def projection_export(self, options, layout):
        shapes = {name: factor_shapes(*dims, options) for name, dims in layout.items()}
        names = {key: key for key in next(iter(shapes.values()), {})}
        return ProjectionExport(names, shapes, effective_alpha(options), getattr(layout, "export_names", None))

    def parameter_sizes(self, options, layout):
        for dims in layout.values():
            for rows, cols in factor_shapes(*dims, options).values():
                yield rows * cols

    def bind(self, run, backbone, layout, device):
        from ...methods.lokr import LoKrBinding

        return LoKrBinding(run, backbone, layout, device)


LOKR = LoKr("lokr", "LoKr")

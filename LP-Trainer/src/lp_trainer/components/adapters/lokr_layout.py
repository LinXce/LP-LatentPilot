"""LoKr shape and scale rules shared by static inspection and runtime binding."""

from ...files import UserError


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

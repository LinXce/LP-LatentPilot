"""Optional LoRA down projection initialization, validated before model loading."""

import json
from pathlib import Path

from ..components.base import Field
from ..files import UserError

INIT = {
    "down_init": Field("kaiming", "新建时的降维矩阵初始化。去均值 SVD 会排除校准的输入均值方向",
                       ("kaiming", "weight_svd", "weight_svd_nodc")),
    "svd_solver": Field("auto", "自动对小矩阵做完整分解，对大矩阵采用近似子空间迭代",
                        ("auto", "exact", "randomized")),
    "svd_slice": Field(0, "从第几段奇异向量开始，0 从首段开始", minimum=0),
    "svd_slice_count": Field(0, "0 为连续切片，正数为交错步幅，须大于切片序号", minimum=0),
    "svd_drop_loud": Field(0, "初始化时排除每个投影平均绝对激活最大的若干输入通道，0 关闭", minimum=0),
    "calibration_samples": Field(8, "自动校准最多使用的本地图文样本数，固定种子抽样", minimum=1),
    "channel_stats": Field("", "可选的逐投影平均绝对激活 safetensors，留空自动校准", path=True),
    "channel_mean": Field("", "可选的逐投影输入均值 safetensors，留空自动校准", path=True),
}


def check_options(options):
    mode = options.get("down_init", "kaiming")
    if mode == "kaiming" and any(options.get(k, f.default) != f.default for k, f in INIT.items()):
        raise UserError("lora.down_init 需选择 SVD 才能设置分解或通道校准参数")
    stride = options.get("svd_slice_count", 0)
    if stride and options.get("svd_slice", 0) >= stride:
        raise UserError("lora.svd_slice 必须小于 svd_slice_count")
    if options.get("channel_mean") and mode != "weight_svd_nodc":
        raise UserError("lora.channel_mean 只用于 weight_svd_nodc")
    if options.get("channel_stats") and not options.get("svd_drop_loud"):
        raise UserError("lora.channel_stats 需要 svd_drop_loud 大于 0")


def _bf16_vector(file, header, name, size):
    """NumPy lacks BF16. Read the selected vector only, after safe_open verified the file."""
    import numpy as np

    if not header:
        length = int.from_bytes(file.read(8), "little")
        if length > 100_000_000:
            raise UserError("校准文件头过大")
        header.update(offset=8 + length, tensors=json.loads(file.read(length)))
    start, end = header["tensors"][name]["data_offsets"]
    if start < 0 or end - start != 2 * size:
        raise UserError(f"校准文件的 BF16 向量长度不符 {name}")
    file.seek(header["offset"] + start)
    bits = np.frombuffer(file.read(2 * size), dtype="<u2", count=size).astype("<u4")
    return (bits << 16).view("<f4")


def check_files(options, layout):
    for key in ("channel_mean", "channel_stats"):
        path = options.get(key)
        if not path:
            continue
        from safetensors import SafetensorError, safe_open
        try:
            import numpy as np

            header = {}
            with safe_open(path, framework="numpy") as src, Path(path).open("rb") as file:
                for name, (cols, _) in layout.items():
                    info = src.get_slice(name)
                    if info.get_shape() != [cols] or info.get_dtype() not in ("F16", "BF16", "F32", "F64"):
                        raise UserError(f"lora.{key} 的通道数或精度不匹配 {name}")
                    with np.errstate(over="ignore", invalid="ignore"):
                        values = (_bf16_vector(file, header, name, cols) if info.get_dtype() == "BF16"
                                  else src.get_tensor(name).astype(np.float32, copy=False))
                    if not np.isfinite(values).all() or (key == "channel_stats" and (values < 0).any()):
                        raise UserError(f"lora.{key} 含无效统计值 {name}")
        except (SafetensorError, KeyError, OSError, TypeError, OverflowError) as exc:
            raise UserError(f"lora.{key} 缺少目标投影或文件不完整 {exc}") from exc


def window(options, rank):
    i, stride = options.get("svd_slice", 0), options.get("svd_slice_count", 0)
    return (i, stride) if stride else (i * rank, 1)


def check_basis(options, name, dims, rank):
    if options.get("down_init", "kaiming") == "kaiming":
        return
    start, stride = window(options, rank)
    excluded = options.get("svd_drop_loud", 0) + int(options["down_init"] == "weight_svd_nodc")
    if start + (rank - 1) * stride >= min(dims[0] - excluded, dims[1]):
        raise UserError(f"lora.svd_slice、通道排除数和 Rank 超出投影空间 {name}")

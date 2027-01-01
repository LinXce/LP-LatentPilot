"""The same options drive TOML parsing, validation, schema and the run snapshot."""

import math
import os
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

from . import __version__
from .components import registry
from .components.base import LR_SCHEDULES, Field
from .components.selection import Selection
from .data.size import SIZE_FIELDS, inactive_size, mp_pixels
from .files import UserError, plain_path, validate_name
from .kernels.settings import MUON_UPDATE, validate_requests

COMMON_FIELDS = {
    "schema_version": Field(1, "配置格式版本", (1,), required=True),
    "model.root": Field("", "本地模型管线、ComfyUI 模型根目录或待补齐的目录", path=True),
    "model.search_dirs": Field([], "额外的本地模型搜索目录，按顺序匹配"),
    "model.cache_dir": Field("", "引擎下载缓存目录，不修改原模型目录", path=True),
    "model.offline": Field(False, "严格离线，禁止自动补齐缺失文件"),
    "model.max_download_gib": Field(0.0, "允许自动补齐的缺件总大小上限，0 不限制", (), 0, 1024),
    "data.directory": Field("", "存放图片和同名 UTF-8 文本标签文件的目录，也可改用 subsets", path=True),
    "data.subsets": Field([], "按连接顺序列出的数据集，各自设置图片目录、文本标签、重复次数和损失倍率"),
    "data.caption_format": Field("text", "文本、逗号分隔的标签和固定提示词都可以同时加前后缀。"
                                 "布局 JSON 含空间信息，不支持前后缀和水平翻转",
                                 ("text", "tags", "layout_json", "fixed")),
    "data.fixed_caption": Field("", "fixed 模式共用的非空提示词，无需同名文本标签文件"),
    "data.caption_extension": Field(".txt", "与图片同名的文本标签文件的扩展名", (".txt", ".caption", ".json")),
    "data.tag_csv": Field("", "将标签转布局或分类排序时使用的本地 CSV，已有布局 JSON 可省略", path=True),
    "data.prefix": Field("", "在文本标签开头添加内容，如需逗号和空格请一并填写。可与后缀同时使用"),
    "data.suffix": Field("", "在文本标签末尾追加内容，如需逗号和空格请一并填写。可与前缀同时使用"),
    "data.recursive": Field(False, "递归扫描子目录，忽略链接和目录联接"),
    "data.repeats": Field(1, "每轮内每个样本出现次数", (), 1, 1000),
    "data.weight": Field(1.0, "当前目录中训练样本的损失倍率", (), 0.0001, 100),
    "data.flip": Field(False, "同时训练水平翻转版本，含方向或文字的图片慎用"),
    "data.alpha_mask": Field(False, "使用图像透明度作为损失区域权重"),
    "data.validation_only": Field(False, "将当前目录的图片全部留作验证，不参与训练、翻转和校准"),
    "data.validation_split": Field(0., "按图片内容划出验证集的比例，0 关闭，与独立验证目录互斥", (), 0, 1.),
    "data.validation_seed": Field(42, "验证集划分和验证噪声的固定种子，独立于训练随机序列", (), 0, 2**32 - 1),
    "data.validation_every": Field(100, "每隔多少次更新验证，0 仅在最后一次更新后验证", (), 0, 100000000),
    "data.validation_limit": Field(0, "每次验证固定抽取的最大图片数，0 使用全部不同图片", minimum=0),
    "data.caption_dropout": Field(0.0, "训练时随机丢弃文本标签、改用空提示的概率", (), 0, 1),
    "data.resolution": Field(1024, "分辨率模式的参考边长。像素上限为边长的平方，与 MP 二选一", (), 64, 2048),
    "data.megapixels": Field(1.048576, "MP 模式的像素上限。1 MP 为 100 万像素，最多 6 位小数。与分辨率二选一，实际尺寸根据原图和分桶向下对齐", (), 0.004096, 4.194304),
    "data.buckets": Field(True, "按宽高比选择分桶，关闭时取正方形中心裁切"),
    "data.max_tokens": Field(0, "含聊天模板的 token 上限，0 不限制。设置正整数后超限报错，不截断", minimum=0),
    "training.precision": Field("bf16", "底模的计算精度。加速模式使用 BF16，确定性模式也支持 FP32", ("bf16", "fp32")),
    "training.adapter_precision": Field(
        "auto", "LoRA 或 LoKr 分支的矩阵计算精度。自动跟随底模输入。主权重和优化器更新保留 FP32。"
                "单独使用 FP32 会增加开销，不能复用依赖 BF16 的微调融合算子", ("auto", "bf16", "fp32")),
    "training.optimizer": Field("adamw", "AdamW 使用两组矩估计，Lion 仅保留一组动量。"
                                "Muon 对二维矩阵做正交化更新，可批量处理同形矩阵",
                                ("adamw", "lion", "muon")),
    "training.beta1": Field(0.9, "AdamW 与 Lion 的第一动量系数", (), 0, 0.99999999),
    "training.beta2": Field(-1.0, "第二动量系数，-1 自动采用 AdamW 0.999 或 Lion 0.99", (), -1, 0.99999999),
    "training.eps": Field(0.0, "数值稳定项，0 使用 AdamW 1e-8 或 Muon 1e-7", (), 0, 1),
    "training.momentum": Field(0.95, "Muon 动量", (), 0, 0.99999999),
    "training.nesterov": Field(True, "Muon 使用 Nesterov 动量"),
    "training.ns_steps": Field(5, "Muon 的 Newton–Schulz 迭代次数", (), 1, 99),
    "training.adjust_lr_fn": Field("match_rms_adamw", "Muon 按矩阵形状缩放更新",
                                   ("match_rms_adamw", "original")),
    "training.muon_update": MUON_UPDATE,
    "training.muon_batch": Field(True, "Muon 将同形状的矩阵分组更新，关闭时逐矩阵更新"),
    "training.schedule": Field("constant", "学习率曲线。预热和保持结束后，按剩余更新次数衰减", LR_SCHEDULES),
    "training.warmup_steps": Field(0, "线性预热更新次数，使用预热比例时设为 0", (), 0, 100000000),
    "training.warmup_ratio": Field(0., "按总更新次数线性预热，如 0.05 表示 5%。向下取整，启用时至少 1 步。0 使用预热步数", (), 0, 1),
    "training.warmup_start_ratio": Field(0., "预热开始前的学习率占目标学习率的比例。第一个更新从该比例向目标值迈进一步", (), 0, 1),
    "training.hold_steps": Field(0, "预热完成后按峰值学习率保持的更新次数，仅适用于衰减曲线", (), 0, 100000000),
    "training.lr_cycles": Field(2, "余弦重启的总周期数，每个周期至少需要两个衰减步，最后一步达到下限", (), 1, 1000000),
    "training.lr_power": Field(1., "多项式衰减的指数。1 为线性，大于 1 时前段下降更快", (), 0.01, 100),
    "training.min_lr_ratio": Field(0.0, "衰减结束时学习率占峰值的比例，如 0.1 表示保留 10%", (), 0, 1),
    "training.ema_window": Field(0.0, "EMA 平均窗口占总更新次数的比例，0 关闭", (), 0, 1),
    "training.ema_device": Field("cpu", "EMA 保存位置", ("cpu", "device")),
    "training.learning_rate": Field(0.0001, "每次更新的学习率", (), 1e-12, 1.0),
    "training.weight_decay": Field(0.01, "解耦权重衰减", (), 0, 1),
    "training.max_grad_norm": Field(1.0, "梯度范数上限，0 表示不裁剪", (), 0, 1000),
    "training.batch_size": Field(1, "Batch Size，每个分桶的微批大小上限", (), 1, 64),
    "training.max_batch_tokens": Field(0, "每批图文 Token 预算，含图像和批内补齐。0 关闭，不截断文本", minimum=0),
    "training.dynamic_batch_size": Field(False, "按图文 Token 预算缩小微批，需要正数预算"),
    "training.token_bucketing": Field(False, "同分辨率内再按每 64 个文本 Token 一档分桶"),
    "training.drop_last": Field(False, "丢弃各桶不足一批的尾部样本，可能使小桶整轮不参与训练"),
    "training.gradient_accumulation_steps": Field(1, "每次更新的微批数，轮末可不足", (), 1, 65536),
    "training.gradient_every": Field(0, "每隔多少次更新记录分层梯度和权重范数，0 关闭", (), 0, 100000000),
    "training.gradient_top_k": Field(3, "记录梯度最集中的 LoRA Down 输入通道，每投影至多一项，0 关闭通道统计", (), 0, 16),
    "training.gradient_checkpointing": Field(True, "反向时重算模型模块以节省显存"),
    "training.max_steps": Field(100, "包含续训已完成步数的全程更新目标", (), 1, 100000000),
    "training.max_epochs": Field(0, "按完整轮次训练，正数时请省略 max_steps", (), 0, 1000000),
    "training.extra_steps": Field(0, "完整续训时在原目标上累计追加的更新步数，仅从原计划终点增加", (), 0, 100000000),
    "training.save_every": Field(10, "每隔几次更新导出 LoRA 或 LoKr 权重。0 关闭步数间隔，结束时仍导出", (), 0, 100000000),
    "training.save_every_epochs": Field(0, "每隔几轮导出权重。只按轮次导出时，将步数间隔设为 0", (), 0, 1000000),
    "training.checkpoint_every": Field(-1, "每隔几次更新保存完整续训状态。0 关闭此间隔，-1 跟随权重步数", (), -1, 100000000),
    "training.checkpoint_every_epochs": Field(-1, "每隔几轮保存完整续训状态。0 关闭此间隔，-1 跟随权重轮次", (), -1, 1000000),
    "training.checkpoint_at_end": Field(True, "完成目标时保存完整续训状态，关闭后最后一步只导出权重。主动停止仍保存续训状态"),
    "training.seed": Field(42, "固定初始化、噪声与每轮样本顺序", (), 0, 2**32 - 1),
    "runtime.device": Field("cuda", "单设备执行", ("cuda", "cpu")),
    "runtime.cache_dir": Field("", "可选跨任务编码缓存，只复用校验通过的相同内容", path=True),
    "runtime.vae_encode_cpu": Field(
        False, "仅用 CPU 以 FP32 编码训练和验证图片，降低首次生成图像缓存的显存峰值。"
        "首次编码较慢，图像缓存按实际设备分开。文本编码、训练和采样解码各自沿用原设备设置。",
    ),
    "runtime.vae_batch_size": Field(1, "VAE 编码时一次最多处理的同尺寸图片数", (), 1, 64),
    "runtime.text_encoder_batch_size": Field(1, "每次编码时最多一起处理多少条 Token 长度相同的文本标签", (), 1, 64),
    "runtime.prefetch_batches": Field(0, "按训练顺序提前读入内存缓存的微批数，0 关闭，不预占 GPU", (), 0, 32),
    "runtime.ram_cache_mib": Field(256, "训练时复用最近读取的图文张量，按主存 MiB 计。0 关闭", minimum=0),
    "sample.prompts": Field([], "按顺序出图。每项包含 prompt、width、height，旧版字符串沿用默认采样尺寸"),
    "sample.negative_prompt": Field("", "CFG 的负向提示"),
    "sample.seed": Field(42, "各次采样沿用同一组独立种子", (), 0, 2**32 - 1),
    "sample.width": Field(1024, "纯文本提示词的默认采样宽度", (), 64, 2048),
    "sample.height": Field(1024, "纯文本提示词的默认采样高度", (), 64, 2048),
    "sample.every_steps": Field(0, "每隔多少次优化器更新出图，0 关闭", (), 0, 100000000),
    "sample.every_epochs": Field(0, "每隔多少个完整轮次出图，0 关闭", (), 0, 1000000),
    "sample.use_ema": Field(False, "使用移动平均权重采样，首次更新前使用初始权重"),
    "sample.at_start": Field(False, "训练前使用初始或恢复权重出图"),
    "sample.at_end": Field(True, "训练正常完成时出图，与间隔触发去重"),
    "resume.state": Field("", "完整保存点目录，接续全局步与优化器状态", path=True),
    "resume.weights": Field("", "仅用兼容的微调权重初始化新任务", path=True),
    "output.directory": Field("", "显式指定尚未创建的独占目录", path=True),
    "output.parent": Field("", "自动分配名称、日期与序号的输出根目录", path=True),
    "output.name": Field("lora", "导出文件名，不含目录或扩展名"),
    "output.export_ema": Field(True, "启用 EMA 平滑时，在普通 LoRA 或 LoKr 权重旁额外保存 -ema 文件。"
                               "关闭不影响采样和续训检查点。新建画布节点关闭，旧配置省略此项时跟随平滑设置"),
    "output.precision": Field("bf16", "LoRA 和 LoKr 导出精度。作用于中间、最终及 EMA 权重。"
                               "Alpha 和完整续训的主权重始终为 FP32", ("bf16", "fp16", "fp32")),
}


def fields_for(selection: Selection) -> dict[str, Field]:
    models = registry.REGISTRY.models
    component = selection.model
    fields = selection.fields(COMMON_FIELDS)
    fields["output.name"] = replace(fields["output.name"], default=selection.adapter.id)
    for key in ("data.resolution", "sample.width", "sample.height"):
        field = fields[key]
        fields[key] = replace(field, multiple_of=component.stride,
                              detail=f"{field.detail}，必须为 {component.stride} 的倍数")
    fields["components.base_model"] = Field(component.id, "训练使用的底模组件", tuple(models))
    fields["components.adapter"] = Field(selection.adapter.id, "训练使用的微调算法",
                                         tuple(item.adapter for item in component.support))
    fields["architecture"] = Field(component.architecture, "旧版架构选择，已由底模组件确定",
                                   tuple(dict.fromkeys(m.architecture for m in models.values())))
    fields["variant"] = Field(component.variant, "旧版变体选择，已由底模组件确定",
                              tuple(m.variant for m in models.values()
                                    if m.architecture == component.architecture))
    return fields


SUBSET_FIELDS = {"directory", "caption_format", "fixed_caption", "caption_extension",
                 "prefix", "suffix", "recursive", "repeats", "weight", "flip", "alpha_mask", "validation_only"}


class SubsetError(UserError):
    def __init__(self, index, field, message):
        super().__init__(message)
        self.index = index
        self.field = "data." + field


def validate_caption(subset, index=0):
    if any("\0" in subset[key] for key in ("fixed_caption", "prefix", "suffix")):
        raise UserError("文本标签含非法字符")
    if (subset["caption_format"] == "fixed") != bool(subset["fixed_caption"].strip()):
        message = ("固定提示词不能为空，请填写 fixed_caption" if subset["caption_format"] == "fixed"
                   else "当前文本标签格式不使用固定提示词，请移除 fixed_caption")
        raise SubsetError(index, "fixed_caption", message)
    if subset["caption_format"] == "layout_json":
        if subset["prefix"] or subset["suffix"] or subset["flip"]:
            field = next(k for k in ("prefix", "suffix", "flip") if subset[k])
            raise SubsetError(index, field, "布局 JSON 含空间信息，不支持文本标签前后缀和水平翻转")


def _validate_data(data, base, fields):
    if data["validation_split"] >= 1:
        raise UserError("data.validation_split 必须小于 1，需保留训练样本")
    if bool(data["directory"]) == bool(data["subsets"]):
        raise UserError("data.directory 与 data.subsets 需要且只能指定一个")
    dirs = []
    uses_tags = False
    for index, raw in enumerate(data["subsets"] or [data]):
        if raw is not data:
            if not isinstance(raw, dict) or not raw.get("directory") or raw.keys() - SUBSET_FIELDS:
                raise UserError(f"data.subsets 每个数据集都需要 directory，允许字段 {sorted(SUBSET_FIELDS)}")
            for k, v in raw.items():
                raw[k] = parse_value(f"data.subsets.{k}", fields["data." + k], v)
            if (not raw["directory"].strip() or "\0" in raw["directory"]
                    or (Path(raw["directory"]).drive and not Path(raw["directory"]).is_absolute())):
                raise UserError("data.subsets.directory 路径无效")
            raw["directory"] = str((base / raw["directory"]).resolve())
        subset = {**data, **raw}
        folder = Path(subset["directory"])
        if not folder.is_dir() or str(folder) in dirs:
            raise UserError(f"数据集目录不存在或重复 {folder}")
        dirs.append(str(folder))
        validate_caption(subset, index)
        uses_tags |= subset["caption_format"] in ("tags", "layout_json")
    held = [s.get("validation_only", data["validation_only"]) for s in (data["subsets"] or [data])]
    if all(held):
        raise UserError("data.validation_only 至少保留一个用于训练的目录")
    if any(held) and data["validation_split"]:
        raise UserError("data.validation_split 与独立验证目录不能同时使用")
    if data["tag_csv"] and (not uses_tags or not Path(data["tag_csv"]).is_file()):
        raise UserError("标签分类表必须是 layout_json 或 tags 使用的本地 CSV 文件")
    return dirs


def validate_prompt_rows(rows, width, height):
    for index, row in enumerate(rows, 1):
        key = f"sample.prompts 第 {index} 项"
        if isinstance(row, dict):
            if set(row) != {"prompt", "width", "height"}:
                raise UserError(f"{key} 只允许并需要 prompt、width、height")
            parse_value(f"{key} 宽度", width, row["width"])
            parse_value(f"{key} 高度", height, row["height"])
            row = row["prompt"]
        if not isinstance(row, str) or not row.strip() or "\0" in row:
            raise UserError(f"{key} 需要非空提示词")


def _validate_sample(sample, fields):
    validate_prompt_rows(sample["prompts"], fields["sample.width"], fields["sample.height"])
    if "\0" in sample["negative_prompt"]:
        raise UserError("sample.negative_prompt 含非法字符")
    triggers = sample["every_steps"] or sample["every_epochs"] or sample["at_start"]
    if triggers and not sample["prompts"]:
        raise UserError("设置了出图时间但未指定 sample.prompts")
    if sample["prompts"] and not (triggers or sample["at_end"]):
        raise UserError("请指定至少一种采样时机")


def _validate_training(config, items):
    train = config["training"]
    if config.get("lora", {}).get("down_init", "kaiming") != "kaiming" and config["resume"]["weights"]:
        raise UserError("resume.weights 已提供初始权重，请移除 SVD 初始化设置")
    if train["dynamic_batch_size"] and not train["max_batch_tokens"]:
        raise UserError("training.dynamic_batch_size 需要设置正数 training.max_batch_tokens")
    if config["runtime"]["prefetch_batches"] and not config["runtime"]["ram_cache_mib"]:
        raise UserError("runtime.prefetch_batches 需要启用 runtime.ram_cache_mib 内存缓存")
    if train["beta2"] < 0 and train["beta2"] != -1:
        raise UserError("training.beta2 请选择 -1 或非负系数")
    if 0 < train["eps"] < 1e-30:
        raise UserError("training.eps 过小，请设为 0 或至少 1e-30")
    kind = train["optimizer"]
    prohibited = (("beta1", "beta2") if kind == "muon" else
                  ("momentum", "nesterov", "ns_steps", "adjust_lr_fn", "muon_batch", "muon_update"))
    for k in (*prohibited, *(("eps",) if kind == "lion" else ())):
        if train[k] != COMMON_FIELDS["training." + k].default:
            raise UserError(f"training.{k} 不用于 {kind} 优化器")
    if train["max_epochs"] and "training.max_steps" in items:
        raise UserError("training.max_epochs 与显式 max_steps 只能选择一个")
    if train["warmup_ratio"] and train["warmup_steps"]:
        raise UserError("training.warmup_ratio 与预热步数不能同时大于 0")
    if train["warmup_start_ratio"] and not (train["warmup_ratio"] or train["warmup_steps"]):
        raise UserError("training.warmup_start_ratio 需要启用预热比例或预热步数")
    if train["schedule"] == "constant":
        for key in ("min_lr_ratio", "hold_steps"):
            if train[key]:
                raise UserError(f"恒定学习率不使用 training.{key}")
    for field, curve in (("lr_cycles", "cosine_restarts"), ("lr_power", "polynomial")):
        if train["schedule"] != curve and train[field] != COMMON_FIELDS["training." + field].default:
            raise UserError(f"training.{field} 只用于 training.schedule = {curve}")
    if config["sample"]["use_ema"] and not train["ema_window"]:
        raise UserError("sample.use_ema 需要启用 training.ema_window")


def schema(base_model=None, adapter=None) -> dict:
    selected = registry.REGISTRY.resolve({}, base_model=base_model, adapter=adapter)
    fields = fields_for(selected)
    return {"engine_id": "lp_trainer", "engine_version": __version__, "schema_version": 1,
            **selected.ids, "components": registry.REGISTRY.catalog(),
            "compatibility": selected.support.describe(selected.model.id),
            "legacy_selectors": ["architecture", "variant"],
            "fields": {k: {**asdict(f), "type": type(f.default).__name__}
                       for k, f in fields.items()},
            "exclusive": [["resume.state", "resume.weights"], ["output.directory", "output.parent"],
                          list(SIZE_FIELDS)],
            "requires": {"data.caption_format=fixed": ["data.fixed_caption"]},
            "one_of": [["data.directory", "data.subsets"]],
            "subset_fields": sorted(SUBSET_FIELDS)}


def parse_value(key, field, value):
    typ = type(field.default)
    if typ is float and type(value) is int:
        value = float(value)
    if type(value) is not typ or (typ is float and not math.isfinite(value)):
        raise UserError(f"{key} 需要有效的 {typ.__name__} 值")
    if field.choices and value not in field.choices:
        raise UserError(f"{key} 仅支持 {field.choices}")
    if field.minimum is not None and value < field.minimum:
        raise UserError(f"{key} 不能小于 {field.minimum}")
    if field.maximum is not None and value > field.maximum:
        raise UserError(f"{key} 不能大于 {field.maximum}")
    if field.multiple_of is not None and value % field.multiple_of:
        raise UserError(f"{key} 必须是 {field.multiple_of} 的倍数")
    if key == "data.megapixels":
        mp_pixels(value)
    return value


def load(path: Path, *, models_only=False, data_only=False, base_model=None, adapter=None) -> dict:
    path = path.resolve(strict=True)
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    return parse(raw, path.parent, models_only=models_only, data_only=data_only,
                 base_model=base_model, adapter=adapter)


def parse(raw, base, *, models_only=False, data_only=False, base_model=None, adapter=None) -> dict:
    """Resolve a native document already parsed in memory, using an explicit base."""
    from copy import deepcopy

    if not isinstance(base, Path) or not base.is_absolute():
        raise UserError("配置基准位置必须为绝对目录")
    raw = deepcopy(raw)
    selected = registry.REGISTRY.resolve(raw, base_model=base_model, adapter=adapter, base=base)
    fields = fields_for(selected)
    items = {}
    groups = {k.split(".")[0] for k in fields if "." in k}
    for k, v in raw.items():
        if k in groups and isinstance(v, dict):
            items.update((f"{k}.{sub}", value) for sub, value in v.items())
        elif k in fields and "." not in k:
            items[k] = v
        else:
            raise UserError(f"不支持的配置项 {k}")
    unknown = items.keys() - fields.keys()
    if unknown:
        raise UserError("不支持的配置项 " + ", ".join(sorted(unknown)))

    if models_only:
        # Planning and model installation should work before a dataset is ready.
        items = {k: v for k, v in items.items()
                 if k.startswith(("model.", "components.")) or "." not in k}
    elif data_only:
        items = {k: v for k, v in items.items()
                 if k.startswith(("components.", "data.", "training.")) or "." not in k}
    # Defaults apply to the active unit only. Old files keep their exact resolved shape.
    inactive = inactive_size(items)
    config = {}
    for key, field in fields.items():
        if key == inactive:
            continue
        if field.required and key not in items:
            raise UserError(f"缺少 {key}")
        value = parse_value(key, field, items.get(key, field.default))
        if isinstance(value, list):
            value = value.copy()
        if field.path and key in items:
            if not value.strip() or "\0" in value:
                raise UserError(f"{key} 路径为空或无效")
            dest = Path(value)
            if dest.drive and not dest.is_absolute():
                raise UserError(f"{key} 不能使用驱动器相对路径")
            dest = base / dest
            if key.startswith("output.") or key in ("model.cache_dir", "runtime.cache_dir"):
                value = str(plain_path(dest))
            elif (items.get("resume.state") and key.startswith(selected.adapter.id + ".")
                  and key.split(".", 1)[1] in selected.adapter.initialization_paths):
                # The checkpoint already contains the initialized matrices. Keep the
                # original path in its settings digest, even if the file was archived.
                value = str(plain_path(dest))
            elif key == "model.root":
                value = str(dest.resolve())
            else:
                if not dest.exists():
                    raise UserError(f"{key} 不存在 {dest}")
                value = str(dest.resolve(strict=True))
        if key == "model.search_dirs":
            dirs = []
            for item in value:
                if (not isinstance(item, str) or not item.strip() or "\0" in item
                        or (Path(item).drive and not Path(item).is_absolute())):
                    raise UserError("model.search_dirs 需要非空目录名")
                dest = base / item
                if not dest.is_dir():
                    raise UserError(f"model.search_dirs 中的目录不存在 {dest}")
                dirs.append(str(dest.resolve()))
            value = list(dict.fromkeys(dirs))
        if "." in key:
            group, name = key.split(".")
            config.setdefault(group, {})[name] = value
        else:
            config[key] = value

    data, out, resume = config["data"], config["output"], config["resume"]
    if data_only:
        _validate_data(data, base, fields)
        _validate_training(config, items)
        return config
    validate_name(out["name"], "output.name")
    model = config["model"]
    if not model["root"]:
        model["root"] = str((base / "models").resolve())
    if model["root"] and Path(model["root"]).exists() and not Path(model["root"]).is_dir():
        raise UserError("model.root 必须是目录")
    for folder in (model["cache_dir"], config["runtime"]["cache_dir"]):
        if not folder:
            continue
        cache = Path(folder)
        if cache.exists() and not cache.is_dir():
            raise UserError(f"缓存路径必须为目录 {cache}")
        for ancestor in (cache, *cache.parents):
            if (ancestor / "resolved.json").is_file() and (ancestor / "inputs.json").is_file():
                raise UserError(f"共享缓存不能指向历史任务目录 {ancestor}")
    if models_only:
        return config
    directories = _validate_data(data, base, fields)
    _validate_sample(config["sample"], fields)
    _validate_training(config, items)
    if config["runtime"].get("low_vram"):
        # Resolve the policy before preflight, cache identity and worker snapshots.
        # The caller's editable values stay untouched. Depth is known at placement.
        config["runtime"].update(auto_offload=True, activation_offload=True,
                                 activation_cache_mib=0, vae_tiling=True)
    selected.validate_choices(config)
    validate_requests(config)
    selected.model.validate_config(config, set(items))
    selected.adapter.validate_options(config[selected.adapter.id], set(items))
    if config["training"]["extra_steps"] and not resume["state"]:
        raise UserError("training.extra_steps 仅适用于完整续训，请先选择已达目标的检查点")
    if resume["state"] and resume["weights"]:
        raise UserError("resume.state 和 resume.weights 只能选择一种")
    if out["directory"] and out["parent"]:
        raise UserError("output.directory 和 output.parent 不能同时指定")
    if not (out["directory"] or out["parent"]):
        out["parent"] = str(plain_path(base / "runs"))
    target = Path(out["directory"] or out["parent"])
    protected = directories.copy()
    protected.extend(v for k, v in model.items() if fields["model." + k].path and v)
    if resume["state"]:
        protected.append(resume["state"])
    if resume["weights"]:
        # An individual initialization file can sit next to a new run. Keep
        # directory inputs and historical run trees protected independently.
        weights = Path(resume["weights"])
        if not weights.is_file() or weights.suffix.lower() != ".safetensors":
            raise UserError("resume.weights 需要已有的 .safetensors 权重文件")
        if target.is_relative_to(weights) or (out["directory"] and weights.is_relative_to(target)):
            raise UserError("权重文件不能与独占输出目录重叠")
    for ck in (config["runtime"]["cache_dir"], model["cache_dir"]):
        if not ck:
            continue
        cache = Path(ck)
        if any(cache.is_relative_to(Path(d)) for d in directories):
            raise UserError(f"缓存目录无效或位于数据集内 {cache}")
        if out["directory"] and cache.is_relative_to(target):
            raise UserError(f"缓存目录不能位于独占输出目录内 {cache}")
    for source in protected:
        src = Path(source)
        if target.is_relative_to(src.parent if src.is_file() else src):
            raise UserError(f"输出不得位于输入目录内 {target}")
    for ancestor in (target, *target.parents):
        if (ancestor / "resolved.json").is_file() and (ancestor / "inputs.json").is_file():
            # The dedicated staged entry points intentionally reopen their own
            # explicit output, but cannot create a child run in a historical run.
            if ancestor != target or not out["directory"]:
                raise UserError(f"输出目录位于历史任务内 {ancestor}")
    if out["directory"] and os.path.lexists(target) and not target.is_dir():
        raise UserError(f"输出目录无效 {target}")
    return config

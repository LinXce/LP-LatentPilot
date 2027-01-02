"""Static field definitions shared by parsing, checkpoint identity and sampling."""

import math
from dataclasses import replace

from .components import registry
from .components.base import LR_SCHEDULES, Field, optimizer_field
from .components.selection import Selection
from .data.size import mp_pixels, resolutions
from .data.slider_options import SLIDER_FIELDS
from .files import UserError
from .kernels.settings import MUON_UPDATE
from .optimizer_spec import MUON_DEFAULTS, MUON_PRECISIONS

COMMON_FIELDS = {
    "schema_version": Field(1, "配置格式版本", (1,), required=True),
    "model.root": Field("", "本地模型管线、ComfyUI 模型根目录或待补齐的目录", path=True),
    "model.search_dirs": Field([], "额外的本地模型搜索目录，按顺序匹配"),
    "model.cache_dir": Field("", "引擎下载缓存目录，不修改原模型目录", path=True),
    "model.offline": Field(False, "严格离线，禁止自动补齐缺失文件"),
    "model.max_download_gib": Field(0.0, "允许自动补齐的缺件总大小上限，0 不限制", (), 0, 1024),
    "data.directory": Field("", "存放图片和同名 UTF-8 文本标签文件的目录，也可改用 subsets", path=True),
    "data.subsets": Field([], "按连接顺序列出的数据集，各自设置图片目录、文本标签、重复次数和损失倍率"),
    "data.stages": Field([], "整条排布统一用 end_step 或 end_epoch，起止均包含在内。sources 从 1 开始，最多 32 段"),
    "data.caption_format": Field("text", "自动识别逐张查找 .txt、.json、.caption，支持文本、标签、布局和多长度 JSON（含 caption 嵌套）。"
                                 "文本、逗号分隔的标签和固定提示词都可以同时加前后缀。"
                                 "多长度 JSON 从同名 .json 的 long、medium、short 中等概率选取一条，验证用第一条有效文本。"
                                 "布局 JSON 含空间信息，不支持前后缀和水平翻转",
                                 ("auto", "text", "tags", "variants", "layout_json", "fixed")),
    "data.fixed_caption": Field("", "fixed 模式共用的非空提示词，无需同名文本标签文件"),
    "data.caption_extension": Field(".txt", "与图片同名的文本标签文件的扩展名", (".txt", ".caption", ".json")),
    "data.tag_csv": Field("", "将标签转布局或分类排序时使用的本地 CSV，已有布局 JSON 可省略", path=True),
    "data.prefix": Field("", "在文本标签开头添加内容，如需逗号和空格请一并填写。可与后缀同时使用"),
    "data.suffix": Field("", "在文本标签末尾追加内容，如需逗号和空格请一并填写。可与前缀同时使用"),
    "data.recursive": Field(False, "递归扫描子目录，忽略链接和目录联接"),
    "data.repeats": Field(1, "每轮内每个样本出现次数", (), 1, 1000),
    "data.sampling_share": Field(0, "数据集采样份数。0 使用重复次数。正整数按比例分配每轮样本，"
                                    "例如三个训练集填 60、25、15。验证集不参与，不能同时自定义重复次数。", (), 0, 1000),
    "data.edits": Field([], "数据集调整。按相对图片名保存裁切位置和排除项，按顺序增删替换逗号分隔的完整标签，不修改源文件。"),
    "data.weight": Field(1.0, "当前目录中训练样本的损失倍率", (), 0.0001, 100),
    "data.flip": Field(False, "同时训练水平翻转版本，含方向或文字的图片慎用"),
    "data.alpha_mask": Field(False, "使用图像透明度作为损失区域权重"),
    "data.mask_directory": Field("", "独立灰度 PNG 目录。按原图相对路径同名匹配，尺寸需与自动转正后的原图一致。"
                                    "白色保留、黑色忽略，灰色按比例计入。与透明蒙版互斥。", path=True),
    "data.mask_invert": Field(False, "反转独立蒙版的黑白方向。只影响损失，不改变送进编码器的图片。"),
    "data.mask_floor": Field(0., "蒙版外的相对损失权重。例如 0.1 保留一成背景权重。"
                                "每张图按有效区域归一化后再乘损失倍率。", (), 0., 1.),
    "data.regularization": Field("off", "类别图按常规去噪目标训练。保持底模用相同噪声和时间步对齐冻结底模的预测，"
                                    "含该类样本的批次多一次前向。两者均不参与验证划分，可另设采样份数和损失倍率。",
                                    ("off", "class", "preserve")),
    "data.validation_only": Field(False, "将当前目录的图片全部留作验证，不参与训练、翻转和校准"),
    "data.validation_split": Field(0., "按图片内容划出验证集的比例，0 关闭，与独立验证目录互斥", (), 0, 1.),
    "data.validation_seed": Field(42, "验证集划分和验证噪声的固定种子，独立于训练随机序列", (), 0, 2**32 - 1),
    "data.validation_every": Field(100, "每隔多少次更新验证，0 仅在最后一次更新后验证", (), 0, 100000000),
    "data.validation_limit": Field(0, "每次验证固定抽取的最大图片数，0 使用全部不同图片", minimum=0),
    "data.caption_dropout": Field(0.0, "训练时随机丢弃文本标签、改用空提示的概率", (), 0, 1),
    "data.resolution": Field(1024, "单档参考边长。像素上限为边长的平方", (), 64, 2048),
    "data.megapixels": Field(1.048576, "像素上限。1 MP 为 100 万像素，最多 6 位小数。实际尺寸根据原图和分桶向下对齐", (), 0.004096, 4.194304),
    "data.resolutions": Field([512, 768, 1024], "多分辨率参考边长列表，每档 64～2048。每张训练图按各档处理，不放大小图。"
                              "同一原图的相同输出尺寸只保留一次，验证图只取最大档"),
    "data.buckets": Field(True, "按宽高比自动分桶，关闭时各档按底模步长裁成正方形"),
    "data.bucket_step": Field(0, "分桶时宽高向下对齐的像素步长。0 跟随底模。步长越大，通常分桶越少，裁切可能越多。"
                               "不能大于最小档边长或原图短边", (), 0, 2048),
    "data.max_tokens": Field(0, "含聊天模板的 token 上限，0 不限制。设置正整数后超限报错，不截断", minimum=0),
    "training.precision": Field("bf16", "底模的计算精度。加速模式使用 BF16，确定性模式也支持 FP32", ("bf16", "fp32")),
    "training.adapter_precision": Field(
        "auto", "微调分支的矩阵计算精度。自动跟随底模输入。微调主权重保留 FP32，优化器状态和正交化精度单独设置。"
                "单独使用 FP32 会增加开销，不能复用依赖 BF16 的微调融合算子", ("auto", "bf16", "fp32")),
    "training.optimizer": optimizer_field("adamw"),
    "training.beta1": Field(0.9, "AdamW、Lion、对应 8bit 版和 Prodigy 的第一动量系数", (), 0, 0.99999999),
    "training.beta2": Field(-1.0, "第二动量系数，-1 自动采用 Lion 系列 0.99、AdamW 系列或 Prodigy 0.999", (), -1, 0.99999999),
    "training.eps": Field(0.0, "数值稳定项，0 使用 AdamW 系列与 Prodigy 1e-8、Muon 1e-7 或 Adafactor 1e-30", (), 0, 1),
    "training.adafactor_clip_threshold": Field(1., "Adafactor 对分解后的更新按均方根裁剪，独立于全局梯度裁剪", (), 1e-8, 1e6),
    "training.prodigy_d_coef": Field(1., "Prodigy 步长估计系数，调小可减缓自适应步长的增长", (), 1e-8, 1e6),
    "training.prodigy_bias_correction": Field(True, "Prodigy 对前期一阶、二阶矩进行偏差修正"),
    "training.prodigy_safeguard_warmup": Field(True, "Prodigy 估计步长时保护预热阶段，避免较小的初始学习率放大估计"),
    "training.momentum": Field(0.95, "Muon 动量", (), 0, 0.99999999),
    "training.nesterov": Field(True, "Muon 使用 Nesterov 动量"),
    "training.muon_momentum_precision": Field(
        MUON_DEFAULTS["muon_momentum_precision"], "Muon 跨步保存的动量。FP32 保留原精度，INT8 每 32 个元素共享一个 "
        "FP32 缩放值，更新时还原为 FP32。会引入量化误差，不改变导出权重精度。完整续训需与检查点一致。",
        MUON_PRECISIONS["muon_momentum_precision"]),
    "training.muon_orthogonalization_precision": Field(
        MUON_DEFAULTS["muon_orthogonalization_precision"], "Muon 的 Newton–Schulz 归一化与矩阵迭代精度。"
        "BF16 为默认值。FP32 可减少舍入误差，可能增加耗时和临时显存。完整续训需与检查点一致。",
        MUON_PRECISIONS["muon_orthogonalization_precision"]),
    "training.ns_steps": Field(5, "Muon 的 Newton–Schulz 迭代次数", (), 1, 99),
    "training.adjust_lr_fn": Field("match_rms_adamw", "Muon 按矩阵形状缩放更新",
                                   ("match_rms_adamw", "original")),
    "training.muon_update": MUON_UPDATE,
    "training.adamw_update": Field(
        "auto", "AdamW 在 CUDA 加速模式下沿用 PyTorch 融合更新，选择原有算子可改用逐张量更新。"
        "仅适用于普通 AdamW，AdamW 8bit 使用自己的实现。完整续训沿用原设置。", ("auto", "legacy")),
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
    "training.learning_rate": Field(0.0001, "每次更新的学习率。Prodigy 使用学习率倍率，未指定时为 1", (), 1e-12, 1.0),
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
    "training.gradient_checkpointing": Field(True, "梯度检查点在反向时重算部分中间结果以节省显存，可能降速。画布选择自动时，按最大微批和显存余量判断能否免重算。手动关闭会禁用依赖重算的缓存，不能同时开启激活卸载、极低显存模式或 FFN 分块。"),
    "training.max_steps": Field(100, "包含续训已完成步数的全程更新目标", (), 1, 100000000),
    "training.max_epochs": Field(0, "按完整轮次训练，正数时请省略 max_steps", (), 0, 1000000),
    "training.stages": Field([], "按训练模型连线顺序执行的阶段。各阶段共享权重、底模、批次和编码缓存，最多 32 段"),
    "training.stage_optimizer": Field("restart", "阶段切换时重建优化器，或沿用与上一段重叠的参数状态。首段从头开始，完整续训从检查点恢复",
                                      ("restart", "inherit")),
    "training.extra_steps": Field(0, "完整续训时在原目标上累计追加的更新步数，仅从原计划终点增加", (), 0, 100000000),
    "training.save_every": Field(10, "每隔几次更新导出微调权重。0 关闭步数间隔，结束时仍导出", (), 0, 100000000),
    "training.save_every_epochs": Field(0, "每隔几轮导出权重。只按轮次导出时，将步数间隔设为 0", (), 0, 1000000),
    "training.checkpoint_every": Field(-1, "每隔几次更新保存完整续训状态。0 关闭此间隔，-1 跟随权重步数", (), -1, 100000000),
    "training.checkpoint_every_epochs": Field(-1, "每隔几轮保存完整续训状态。0 关闭此间隔，-1 跟随权重轮次", (), -1, 1000000),
    "training.checkpoint_minutes": Field(0, "距上次保存完整状态满几分钟后，在下一次更新结束时保存检查点。0 关闭，不额外导出权重", minimum=0),
    "training.checkpoint_keep": Field(0, "仅保留本次任务最近的 N 个自动检查点。0 全部保留。手动、停止、最终检查点及导出权重不参与清理", minimum=0),
    "training.checkpoint_reserve_gib": Field(0., "输出盘可用空间接近预留值时尽量保存并停止，单位 GiB。0 关闭，不会清理其他文件", minimum=0),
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
    "runtime.prefetch_batches": Field(0, "按训练顺序提前读入内存的微批数。按缓存容量缩短预取，准备阶段可并行复用编码。0 关闭，不预占 GPU", (), 0, 32),
    "runtime.ram_cache_mib": Field(256, "训练时复用最近读取的图文张量，按主存 MiB 计。0 关闭", minimum=0),
    # Omission preserves existing native configs and workflows with scheduled previews.
    "sample.enabled": Field(True, "启用训练期间的自动采样。关闭后保留提示词和时机，跳过采样提示词预编码和自动出图。仍可手动采样。"),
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
    "output.dora_format": Field("comfy", "DoRA 导出方式。本机 ComfyUI 兼容按原底模通道范数换算幅度，"
                                "标准 DoRA 按加入低秩增量后的方向归一化。均保留原始续训参数。", ("comfy", "standard")),
    "output.export_ema": Field(True, "启用 EMA 平滑时，在普通微调权重旁额外保存 -ema 文件。"
                               "关闭不影响采样和续训检查点。新建画布节点关闭，旧配置省略此项时跟随平滑设置"),
    "output.precision": Field("bf16", "微调权重导出精度。作用于中间、最终及 EMA 权重。"
                               "Alpha 和完整续训的主权重始终为 FP32", ("bf16", "fp16", "fp32")),
}


def fields_for(selection: Selection) -> dict[str, Field]:
    models = registry.REGISTRY.models
    component = selection.model
    fields = selection.fields(COMMON_FIELDS)
    fields.update({"data." + name: spec for name, spec in SLIDER_FIELDS.items()})
    fields["output.name"] = replace(fields["output.name"], default=selection.adapter.id)
    for key in ("data.resolution", "data.resolutions", "data.bucket_step", "sample.width", "sample.height"):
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


def parse_value(key, field, value):
    if key == "training.optimizer" and isinstance(value, str):
        value = value.casefold()
        # Accept the historical shorthand on import, expose one canonical choice.
        if value == "adaw8bit":
            value = "adamw8bit"
    typ = type(field.default)
    if typ is float and type(value) is int:
        value = float(value)
    if type(value) is not typ or (typ is float and not math.isfinite(value)):
        raise UserError(f"{key} 需要有效的 {typ.__name__} 值")
    if field.choices and value not in field.choices:
        raise UserError(f"{key} 仅支持 {field.choices}")
    if key == "data.resolutions":
        return resolutions(value, field.multiple_of or 1)
    if field.minimum is not None and value < field.minimum:
        raise UserError(f"{key} 不能小于 {field.minimum}")
    if field.maximum is not None and value > field.maximum:
        raise UserError(f"{key} 不能大于 {field.maximum}")
    if field.multiple_of is not None and value % field.multiple_of:
        raise UserError(f"{key} 必须是 {field.multiple_of} 的倍数")
    if key == "data.megapixels":
        mp_pixels(value)
    if key == "lora.block_ranks":
        from .components.projection_policy import block_ranks

        return block_ranks(value)
    if key.endswith(".block_lr"):
        from .components.rates import ranges

        return ranges(value, key=key)
    if key.startswith("data.") and key.endswith(".edits"):
        from .data.adjustments import changes

        changes(value)
    return value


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

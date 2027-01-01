"""Native options for the two opt-in directional LoRA objectives. No torch import."""

from pathlib import Path

from ..components.base import Field
from ..files import UserError

SLIDER_FIELDS = {
    "slider_mode": Field("off", "Slider LoRA 训练来源。配对图片按相对文件名对齐，文本方向只需三条提示词",
                         ("off", "paired", "text")),
    "slider_positive_dir": Field("", "正向图片目录，训练后加载正权重时趋向这一侧", path=True),
    "slider_negative_dir": Field("", "负向图片目录，训练后加载负权重时趋向这一侧", path=True),
    "slider_target": Field("", "两端共用的中性描述。图片配对可留空并使用同名 .txt，文本方向必须填写"),
    "slider_positive": Field("", "描述正向效果的完整提示词，保留中性描述中的主体与构图"),
    "slider_negative": Field("", "描述反向效果的完整提示词。它定义滑块另一端，和采样负面提示词分开"),
    "slider_guidance": Field(1., "文本方向的目标差值倍率，数值越大，正负目标越远。与采样 CFG 分开", minimum=1e-6),
    "slider_steps": Field(2, "文本方向每批先用冻结底模从纯噪声走向本次时间步的 Euler 步数。越高越慢", (), 1, 64),
    "slider_strength": Field(1., "训练时对 LoRA 分支分别应用此倍率的正负值，不改变 Alpha 或导出格式", minimum=1e-6),
    "slider_protect": Field("", "可选，填写需要保持原样的无关概念描述。每批增加一次底模预测和两次正负向训练，留空无额外计算"),
    "slider_protect_weight": Field(1., "保护词损失相对方向损失的倍率。越高越优先保持底模响应，可能减弱滑块效果", minimum=1e-6, maximum=1000.),
}

SLIDER_DEFAULTS = {key: field.default for key, field in SLIDER_FIELDS.items()}
PAIR_FIELDS = ("slider_negative_dir", "slider_positive_dir")
TEXT_PROMPTS = ("slider_negative", "slider_target", "slider_positive")
TEXT_FIELDS = ("slider_negative", "slider_positive", "slider_guidance", "slider_steps")
SLIDER_REQUIRED = {mode: ["data." + key for key in keys]
                   for mode, keys in (("paired", PAIR_FIELDS), ("text", TEXT_PROMPTS))}


def active(data):
    return data.get("slider_mode", "off") != "off"


def validate_slider(cfg, fields):
    """Accept one unambiguous source. Never silently ignore a regular dataset."""
    data = cfg["data"]
    paired = data.get("slider_mode") == "paired"
    if not active(data):
        for key, default in SLIDER_DEFAULTS.items():
            if data.get(key, default) != default:
                raise UserError(f"data.{key} 需要先选择 data.slider_mode")
        return None
    if cfg["components"]["adapter"] != "lora":
        raise UserError("data.slider_mode 仅适用于 LoRA，请在微调算法中选择 LoRA")
    if data["directory"] or data["subsets"]:
        raise UserError("data.slider_mode 与普通数据集互斥，请只连接一个 Slider LoRA 数据源")
    for key in (TEXT_FIELDS if paired else PAIR_FIELDS):
        if data[key] != SLIDER_DEFAULTS[key]:
            raise UserError(f"data.{key} 与当前 data.slider_mode 不匹配")
    for key in ("fixed_caption", "caption_format", "caption_extension", "prefix", "suffix",
                "recursive", "repeats", "sampling_share", "edits", "weight", "flip", "alpha_mask",
                "mask_directory", "mask_invert", "mask_floor", "regularization", "validation_only", "tag_csv"):
        if data[key] != fields["data." + key].default:
            raise UserError(f"data.{key} 只适用于普通数据集，请在 Slider LoRA 中设置两端和共用描述")
    for key in (*TEXT_PROMPTS, "slider_protect"):
        value = data[key].strip()
        if "\0" in value or len(value.encode("utf8")) > 2**20:
            raise UserError(f"data.{key} 含非法字符或超过 1 MiB")
        if key != "slider_protect" and not paired and not value:
            raise UserError(f"data.{key} 文本方向需要中性、正向和负向三条提示词")
        data[key] = value
    if not data["slider_protect"] and data["slider_protect_weight"] != 1.:
        raise UserError("data.slider_protect_weight 需要先填写保护词")
    if data["slider_protect"] and data["slider_protect"] in (data["slider_positive"], data["slider_negative"]):
        raise UserError("data.slider_protect 不能与任意一端的提示词相同")
    if paired:
        if data["validation_split"] >= 1:
            raise UserError("data.validation_split 必须小于 1，需保留训练样本")
        for key in PAIR_FIELDS:
            if not data[key] or not Path(data[key]).is_dir():
                raise UserError(f"data.{key} 请选择已有的图片目录")
        a, b = (Path(data[key]) for key in PAIR_FIELDS)
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise UserError("data.slider_negative_dir 正负目录不能相同或互相包含")
        return [str(a), str(b)]
    if data["slider_positive"] == data["slider_negative"]:
        raise UserError("data.slider_negative 正负方向提示词不能相同")
    if data["validation_split"] or data["caption_dropout"]:
        key = "validation_split" if data["validation_split"] else "caption_dropout"
        raise UserError(f"data.{key} 不适用于纯文本方向，请设为 0")
    options = cfg.get("lora", {})
    if not any(cfg["resume"].values()) and (
        (options.get("down_init") == "weight_svd_nodc" and not options.get("channel_mean"))
        or (options.get("svd_drop_loud") and not options.get("channel_stats"))
    ):
        raise UserError("纯文本方向没有图片可供自动校准，请提供通道统计文件或改用普通初始化")
    return []

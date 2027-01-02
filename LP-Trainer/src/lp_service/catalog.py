"""Execution contract for Canvas v1, derived from the engine, independent of Vue."""

from functools import lru_cache

from lp_trainer import __version__
from lp_trainer.components.base import Field
from lp_trainer.components.registry import REGISTRY
from lp_trainer.config import SUBSET_FIELDS, schema
from lp_trainer.files import fingerprint
from lp_trainer.models.packing import FORMATS as PACKING_FORMATS
from lp_trainer.models.packing import TEXT_FORMATS as TEXT_PACKING_FORMATS
from lp_trainer.phases import SCOPE, TRAINING

from .errors import Problem
from .graph_limits import MAX_EDGES, MAX_NODES
from .modules import ACCELERATION, KERNEL_PARTS, MODULES

NAMES = {
    "model": "底模组件",
    "adapter": "微调算法",
    "new_lora": "新建 LoRA",
    "layer_group": "分层训练策略",
    "train_stage": "训练阶段",
    "value": "参数值",
    "subset": "数据集",
    "slider": "Slider LoRA",
    "dataset": "数据集处理",
    "data_stage": "数据集阶段",
    "data_schedule": "数据集排布",
    "optimizer": "优化器与学习率",
    "runtime": "训练加速",
    "output": "权重输出",
    "checkpoint": "续训检查点",
    "sample": "采样出图",
    "state": "完整续训",
    "weights": "权重初始化",
    "train": "训练任务",
    "chart": "训练曲线",
    "comparison": "实验对比",
    "gallery": "采样对比",
    "artifacts": "保存点与权重",
    "preview": "预处理预览",
    "statistics": "数据集统计",
    "plan_preview": "训练计划预览",
}
OUTPUTS = {
    "model": ("base", "底模"),
    "adapter": ("adapted", "训练模型"),
    "new_lora": ("adapted", "训练模型"),
    "layer_group": ("group", "分组"),
    "train_stage": ("adapted", "阶段模型"),
    "value": ("value", "参数值"),
    "subset": ("subset", NAMES["subset"]),
    "slider": ("subset", "滑块数据"),
    "dataset": ("data", "训练数据"),
    "data_stage": ("data_stage", "数据集阶段"),
    "data_schedule": ("scheduled_data", "排布数据"),
    "optimizer": ("optimizer", "更新策略"),
    "runtime": ("runtime", "加速"),
    "output": ("output", "保存"),
    "checkpoint": ("checkpoint", "检查点"),
    "sample": ("sample", "采样"),
    "state": ("state", "完整状态"),
    "weights": ("weights", "权重"),
}
SINKS = ("output", "checkpoint", "sample")
OBSERVERS = {
    "chart": ("metrics", "指标"),
    "gallery": ("previews", "样图"),
    "artifacts": ("artifacts", "产物"),
}
OPTIM = {
    "optimizer",
    "beta1", "beta2", "eps", "momentum", "nesterov", "ns_steps", "adjust_lr_fn", "muon_batch", "muon_update",
    "muon_momentum_precision", "muon_orthogonalization_precision", "adamw_update",
    "adafactor_clip_threshold", "prodigy_d_coef", "prodigy_bias_correction", "prodigy_safeguard_warmup",
    "learning_rate",
    "weight_decay",
    "max_grad_norm",
    "schedule",
    "warmup_steps",
    "warmup_ratio", "warmup_start_ratio", "hold_steps", "lr_cycles", "lr_power",
    "min_lr_ratio",
}
SUBSET = SUBSET_FIELDS
BASE = "components.base_model"
MODEL_PATHS = ("model.root", "model.transformer", "model.text_encoder", "model.tokenizer",
               "model.vae", "model.search_dirs")
DATA_FIELDS = {"data." + name for name in SUBSET}
SPECIAL = {"schema_version", "architecture", "variant"}
ROOT_FIELDS = {
    BASE: "model",
    "components.adapter": "adapter",
    "lora.groups": "protocol",
    "training.stages": "protocol",
    "data.stages": "protocol",
    "data.end_step": "data_stage",
    "data.end_epoch": "data_stage",
    "training.stage_optimizer": "train_stage",
    "resume.state": "state",
    "training.extra_steps": "state",
    "resume.weights": "weights",
}


def has_model_source(params):
    """A cache folder or model family alone must never count as a local model binding."""
    return any(params.get(key) for key in MODEL_PATHS)


def owner(key, adapter):
    if key in SPECIAL:
        return "protocol"
    if key in ROOT_FIELDS:
        return ROOT_FIELDS[key]
    section, name = key.split(".", 1)
    if section == "data":
        if name.startswith("slider_"):
            return "slider"
        return "subset" if name in SUBSET else "dataset"
    if section == adapter:
        return "adapter"
    if section == "training":
        if name in OPTIM:
            return "optimizer"
        if name in ("precision", "adapter_precision", "gradient_checkpointing"):
            return "runtime"
        if name in ("save_every", "save_every_epochs"):
            return "output"
        if name.startswith("checkpoint_"):
            return "checkpoint"
        return "train"
    if section not in ("model", "output", "runtime", "sample"):
        raise ValueError(f"参数尚未分配到节点 {key}")
    return section


def socket(key, label, *types, optional=False, many=False):
    return dict(id=key, label=label, types=types or (key,), many=many, required=not optional)


def dependency_nodes():
    """Input dependencies for compilation, including the policy needed before training."""
    result = {key: dict(title=title, version=1, inputs=[], outputs=[]) for key, title in NAMES.items()}
    for key, spec in OUTPUTS.items():
        result[key]["outputs"] = [socket(*spec)]
    for kind in ("new_lora", "adapter"):
        result[kind]["inputs"] = [socket("base", "底模")]
    result["train_stage"]["inputs"] = [socket("adapted", "训练模型")]
    result["train_stage"]["fields"] = [*("training." + k for k in TRAINING),
                                 *(m + "." + k for m in REGISTRY.adapters for k in SCOPE)]
    result["dataset"]["inputs"] = [socket("subset", NAMES["subset"], many=True)]
    result["data_stage"]["inputs"] = [socket(*OUTPUTS["dataset"])]
    result["data_stage"]["fields"] = ["data.end_step", "data.end_epoch"]
    result["data_schedule"]["inputs"] = [socket(*OUTPUTS["data_stage"], many=True)]
    data = socket(*OUTPUTS["dataset"], "data", "scheduled_data")
    result["train"]["inputs"] = [
        socket("adapted", "训练模型"),
        data,
        socket("output", "保存"),
        socket("optimizer", "更新策略", optional=True),
        socket("runtime", NAMES["runtime"], optional=True),
        socket(*OUTPUTS["sample"], optional=True),
        socket(*OUTPUTS["checkpoint"], optional=True),
        socket("initial", "起点", "state", "weights", optional=True),
    ]
    for key, spec in OBSERVERS.items():
        result[key]["inputs"] = [socket(*spec)]
        result["train"]["outputs"].append(socket(*spec))
    result["preview"]["inputs"] = [data]
    result["statistics"]["inputs"] = [data, socket("base", "底模", optional=True),
                                       socket("batch", "批次", optional=True)]
    result["comparison"]["inputs"] = [socket("metrics", "训练任务", many=True)]
    result["plan_preview"]["inputs"] = [socket("metrics", "训练任务")]
    for kind, part in MODULES.items():
        result[kind] = dict(
            title=part.title, version=1, inputs=[], outputs=[socket(kind, part.label)],
            module={"host": part.host, "fields": part.fields},
        )
        result[part.host]["inputs"].append(dict(socket(kind, part.label, optional=True), module=True))
    # Older workflows can still route operators through kernels → precision.
    # Each direct input is typed and single-source, just like its nested peer.
    result["runtime"]["strategies"] = ACCELERATION
    for kind, part in KERNEL_PARTS.items():
        result[kind]["module"]["hosts"] = ("runtime", part.host)
        result["runtime"]["inputs"].append(dict(socket(kind, part.label, optional=True), module=True))
    result["layer_group"]["inputs"].append(dict(socket("layers", "训练范围", optional=True), module=True))
    result["layer_group"]["fields"] = [*MODULES["layers"].fields, "lora.rank", "lora.alpha",
                                      "training.learning_rate"]
    result["new_lora"]["inputs"].insert(1, socket("group", "分组", many=True, optional=True))
    for kind, item in result.items():
        if kind not in {"value", "data_stage", "data_schedule", "model", "state", "weights", "preview", "statistics", "plan_preview", "comparison", "dit", "text_encoder",
                        "tokenizer", "vae", *OBSERVERS}:
            item["inputs"].append(socket("value", "共享参数", many=True, optional=True))
    return result


DEPENDENCIES = dependency_nodes()


def nodes():
    """Expose the data flow on the canvas without changing execution dependencies."""
    result = dict(DEPENDENCIES)
    train = result["train"]
    result["train"] = dict(
        train,
        inputs=[pin for pin in train["inputs"] if pin["id"] not in SINKS],
        outputs=[*(socket(*OUTPUTS[kind], optional=kind != "output") for kind in SINKS),
                 *(dict(pin, required=False, many=True) for pin in train["outputs"])],
    )
    for kind in SINKS:
        node = result[kind]
        inputs = [socket(kind, "训练任务", many=True)]
        inputs.extend(dict(pin, required=True) if pin["id"] == "prompts" else pin for pin in node["inputs"])
        result[kind] = dict(node, inputs=inputs, outputs=[])
    return result


NODES = nodes()


def capabilities():
    return dict(
        api=1,
        workflow=1,
        engine_version=__version__,
        quantization_modes=list(PACKING_FORMATS),
        text_quantization_modes=list(TEXT_PACKING_FORMATS),
        components=REGISTRY.catalog(),
        nodes=NODES,
        features=[
            "catalog",
            "resources",
            "checks",
            "cancel_check",
            "native",
            "queue",
            "submission_receipt",
            "stream",
            "downloads",
            "artifacts",
            "artifact_file_check",
            "samples",
            "shutdown",
            "history",
            "history_delete",
            "restore",
            "branches",
            "output_sink",
            "training_sinks",
            "slider_lora",
            "slider_pairs",
            "prompt_sizes",
            "control",
            "live_controls",
            "extend_training",
            "recovery",
            "weight_trials",
            "sampling_inputs",
            "local_sampling",
            "model_quantization",
            "training_choices",
            "weight_copy",
            "weight_inspection",
            "forecasts",
            "training_timeline",
            "curve_events",
            "queue_management",
            "run_annotations",
            "run_notifications",
            "diagnostics",
            "modules",
            "preview",
            "lora_design",
            "layer_groups",
            "training_stages",
            "data_stages",
            "data_stage_epochs",
            "auto_captions",
            "batch_planning",
            "warmup_ratio",
            "training_controls",
            "low_vram",
            "vram_budget",
            "vae_encode_cpu",
            "experiments",
            "metric_windows",
            "device_monitor",
            "model_projections",
            "kernel_node",
            "library",
            "library_sets",
            "library_sort",
            "workflow_files",
            "workflow_storage",
            "dataset_gallery",
            "dataset_choices",
            "dataset_cover",
            "dataset_edits",
            "dataset_versions",
            "workflow_links",
            "workflow_versions",
            "batch_training",
            "dataset_quality",
            "storage",
            "local_tuning",
            "multi_bucket_tuning",
            "batch_tuning",
            "timing_profile",
            "adaptive_tuning",
            "acceleration_policy",
            "node_presets",
            "prompt_search",
            "browse_filter",
            "monitor",
        ],
        limits={"nodes": MAX_NODES, "edges": MAX_EDGES},
    )


def field_object(meta):
    """Convert catalog metadata back to the engine's parameter definition."""
    return Field(**{k: v for k, v in meta.items() if k not in ("owner", "type")})


def accepts(kind, key, field):
    part = MODULES.get(kind)
    if part:
        return key in part.fields
    if kind in ("layer_group", "train_stage", "data_stage"):
        return key in NODES[kind]["fields"]
    if kind == "new_lora":
        return field["owner"] == "adapter" and key.startswith("lora.")
    return field["owner"] == kind


def shareable(key, field):
    return (not field["path"] and key not in {"data.subsets", "data.stages", "data.end_step", "data.end_epoch", "data.slider_mode", "lora.groups", "model.search_dirs",
                                             "training.stages", "output.name", "lora.block_ranks", "runtime.auto_checkpoint"}
            and not key.startswith(("components.", "model.", "resume.")))


@lru_cache(maxsize=len(REGISTRY.matrix))
def _catalog(base_model, adapter):
    meta = schema(base_model, adapter)
    if set(meta["subset_fields"]) != SUBSET:
        raise ValueError("数据集节点的字段与引擎不符")
    for key, f in meta["fields"].items():
        f["owner"] = owner(key, adapter)
    # A stage stores one inclusive endpoint. Its start follows the previous
    # endpoint, so editing either side of a boundary cannot create a gap.
    meta["fields"]["data.end_step"] = dict(
        meta["fields"]["training.max_steps"], owner="data_stage", default=1000,
        detail="本阶段最后一次更新的步数（含当步）。按结束步数从小到大排布，最后一段决定总步数。",
    )
    meta["fields"]["data.end_epoch"] = dict(
        meta["fields"]["training.max_epochs"], owner="data_stage", default=1, minimum=1,
        detail="本阶段最后一轮的全程编号（含当轮）。预检按每段实际批次和梯度累积计算更新步数。",
    )
    assigned = set()
    for part in MODULES.values():
        for key in part.fields:
            if key not in meta["fields"] or (part.host == "new_lora" and adapter != "lora"):
                continue
            # Nested components refine their parent. Siblings must remain disjoint.
            if (part.host, key) in assigned or not accepts(part.host, key, meta["fields"][key]):
                raise ValueError(f"组件参数归属错误 {key}")
            assigned.add((part.host, key))
    return meta


def catalog(base_model, adapter):
    if (base_model, adapter) not in REGISTRY.matrix:
        raise Problem("不支持的底模和微调算法组合", code="components")
    return _catalog(base_model, adapter)


def _catalogs():
    return {f"{model}/{adapter}": catalog(model, adapter) for model, adapter in REGISTRY.matrix}


@lru_cache(maxsize=1)
def _catalog_revisions():
    # One process has one immutable component registry. A version number alone
    # cannot distinguish local edits to field defaults or compatibility rules.
    return {key: fingerprint(meta) for key, meta in _catalogs().items()}


def canvas_capabilities():
    return {**capabilities(), "catalog_revisions": _catalog_revisions().copy()}


def snapshot():
    return {"capabilities": canvas_capabilities(), "catalogs": _catalogs()}

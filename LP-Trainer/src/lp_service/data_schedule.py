"""Compile independent processing branches into a path-free data schedule."""
from pathlib import Path

from lp_trainer.data import arrangement
from lp_trainer.data.size import active_size
from lp_trainer.files import UserError

from .bindings import assemble
from .errors import Problem, require

END = "data.end_step"
END_EPOCH = "data.end_epoch"
STEP = "training.max_steps"


def _inputs(branch, node, port):
    return [branch.index[e["source"]] for e in branch.incoming[node["id"]] if e["port"] == port]


def _settings(branch, roots, group):
    origins = {}
    settings = assemble(branch, group, roots, origins)
    try:
        size = active_size(settings)
    except UserError as exc:
        raise Problem(str(exc), node=group["id"], field="data.resolution") from exc
    geometry = {}
    for key in (size, "data.buckets", "data.bucket_step"):
        geometry[key[5:]] = settings.get(key, branch.fields[key]["default"])
    shared = {k: v for k, v in settings.items() if k[5:] not in arrangement.PROCESSING}
    return geometry, shared, origins


def compile_schedule(branch, roots, flat, sources):
    schedule, = branch.groups["data_schedule"]
    stages = _inputs(branch, schedule, "data_stage")
    require(not branch.groups["slider"], "数据集排布不能与 Slider LoRA 混用", node=schedule["id"])
    require(len(stages) <= arrangement.MAX_STAGES, f"最多支持 {arrangement.MAX_STAGES} 个数据集阶段",
            node=schedule["id"])
    ending = {}
    unit = None
    for stage in stages:
        opts = assemble(branch, stage, roots, {})
        key = END_EPOCH if END_EPOCH in opts else END
        require(not (END_EPOCH in opts and END in opts), "结束步数与结束轮次只能选择一个",
                node=stage["id"], field=key)
        require(unit is None or key == unit, "同一数据集排布不能混用步数和轮次",
                node=stage["id"], field=key)
        unit = key
        end = opts.get(unit, branch.fields[unit]["default"])
        label = "结束轮次" if unit == END_EPOCH else "结束步数"
        require(end, f"请填写数据集阶段的{label}", node=stage["id"], field=unit)
        require(end not in ending, f"数据集阶段的{label} {end} 重复", node=stage["id"], field=unit)
        ending[end] = stage

    endpoint = unit.removeprefix("data.")
    subsets, indices, windows = [], {}, []
    shared = None
    for index, (end, stage) in enumerate(sorted(ending.items())):
        group, = _inputs(branch, stage, "data")
        geometry, common, origins = _settings(branch, roots, group)
        if shared is None:
            shared = common
        for key in shared.keys() | common.keys():
            default = branch.fields[key]["default"]
            require(shared.get(key, default) == common.get(key, default),
                    f"{key} 为各阶段共用设置，请在数据集处理节点中保持一致",
                    node=origins.get(key, group["id"]), field=key)
        for key, value in common.items():
            flat[key] = value
            sources.setdefault(key, origins[key])
        prefix = f"data.stages.{index}"
        for name in geometry:
            sources[f"{prefix}.{name}"] = origins.get("data." + name, group["id"])
        sources[prefix] = sources[f"{prefix}.{endpoint}"] = stage["id"]
        folder_set, numbers = set(), []
        for node in _inputs(branch, group, "subset"):
            identifier = node["id"]
            if identifier not in indices:
                bindings = {}
                params = assemble(branch, node, roots, bindings)
                folder = params.get("data.directory")
                require(folder and Path(folder).is_dir(), "请在「数据集」中绑定图片目录",
                        node=identifier, field="data.directory")
                position = len(subsets)
                for key in params:
                    sources[f"data.subsets.{position}.{key[5:]}"] = bindings[key]
                subsets.append({k[5:]: params[k] for k in sorted(params)})
                indices[identifier] = position + 1
            number = indices[identifier]
            directory = Path(subsets[number - 1]["directory"])
            require(directory not in folder_set, "同一阶段的数据集目录不能重复",
                    node=identifier, field="data.directory")
            folder_set.add(directory)
            numbers.append(number)
        windows.append({endpoint: end, "sources": numbers, **geometry})

    flat["data.stages"] = windows
    flat["data.subsets"] = subsets
    sources["data.stages"] = sources["data.subsets"] = schedule["id"]
    # Leave both the original steps and epochs in the editable train node.
    # Disconnecting the schedule restores the old duration.
    for name in (STEP, "training.max_epochs"):
        flat.pop(name, None)
        sources.pop(name, None)
    if not branch.groups["train_stage"]:
        duration = "training.max_epochs" if unit == END_EPOCH else STEP
        flat[duration] = windows[-1][endpoint]
        sources[duration] = schedule["id"]

"""Stand-alone sampling from a saved model group and explicitly granted adapter files."""

import re
from threading import BoundedSemaphore

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import file_stamp, fingerprint, plain_path
from lp_trainer.models.scope import limited_to, verify
from lp_trainer.sample_weights import inspect_local
from lp_trainer.weight_trials import combinations, options

from .errors import require
from .inspection import authorized
from .library_content import ADAPTER_ROLES, model_config


def model_group(library, ref):
    require(isinstance(ref, dict) and set(ref) == {"id", "revision", "group"}
            and isinstance(ref["id"], str) and re.fullmatch("[0-9a-f]{32}", ref["id"])
            and type(ref["revision"]) is int and type(ref["group"]) is int,
            "请从模型管理中选择底模和路径组")
    entry = library.read(ref["id"])
    require(entry["kind"] == "model", "请选择模型条目")
    require(entry["revision"] == ref["revision"], "模型条目已变化，请刷新并重新选择", status=409)
    collection = entry.get("collection")
    choices = collection["entries"] if collection else [{"name": "", "params": entry["payload"]}]
    require(0 <= ref["group"] < len(choices), "路径组已变化，请刷新模型", status=409)
    group = choices[ref["group"]]
    cfg = model_config(library.roots, group["params"])
    return cfg, {"name": entry["name"], "group": group["name"], "base_model": cfg["components"]["base_model"]}


def _files(parts):
    # Per-file identity is inexpensive to compare in the parent. Content digests
    # and torch imports are deferred to the isolated worker, after confirmation.
    return fingerprint({name: [(row["path"], row["size"], row["mtime_ns"], row.get("file_id"),
                                row.get("ctime_ns")) for row in part["files"]] for name, part in parts.items()})


def _weight(roots, ref, model, parts, *, expected=None):
    path = plain_path(roots.resolve(ref, ADAPTER_ROLES))
    stamp = file_stamp(path.stat())
    if expected is not None:
        require(expected == stamp, "本地权重已变化，请重新核对", status=409)
    checked = inspect_local(path, model, parts["transformer"].get("config"), digest=expected is not None)
    require(file_stamp(path.stat()) == stamp, "读取过程中权重已变化，请重新选择", status=409)
    metadata = checked.info.metadata
    step = metadata.get("step", "")
    item = {"name": path.name, "adapter": checked.report["adapter"], "layers": len(checked.projections),
            "step": int(step) if re.fullmatch(r"[0-9]{1,12}", step) else 0,
            "ema": metadata.get("ema", "").lower() == "true"}
    if expected is not None:
        item.update(checked=checked, path=str(path), sha256=checked.report["sha256"], stamp=stamp)
    return path, stamp, item


def prepare(library, form):
    require(isinstance(form, dict) and set(form) == {"model", "device", "assets", "strengths", "baseline", "sample"},
            "请核对底模、设备、权重和采样参数")
    device = form["device"]
    require(device in ("cuda", "cpu"), "请选择 CUDA 或 CPU")
    cfg, label = model_group(library, form["model"])
    cfg["runtime"].update(device=device, auto_offload=device == "cuda")
    cfg["training"]["precision"] = "bf16" if device == "cuda" else "fp32"
    selection = REGISTRY.resolve(cfg)
    selection.validate_choices(cfg)
    model = selection.model
    sample = options(cfg, form["sample"])
    count = len(sample["prompts"])
    variants = combinations(form["assets"], form["strengths"], form["baseline"], count, max_key=4096)
    roots = library.roots
    with limited_to(authorized(roots)):
        plan = model.plan(cfg["model"])
        require(not plan.missing, "本地底模缺少文件，请在模型管理中补齐 " + "、".join(list(plan.missing)[:4]))
        verify(plan)
        parts = model.resolve(cfg["model"], full=False, acquire=False, plan=plan)
        model.validate_prompts(sample, parts)
    weights, stamps, seen = {}, {}, set()
    for ref in form["assets"]:
        path, stamp, item = _weight(roots, ref, model, parts)
        require(path not in seen, "不能通过不同的目录引用重复选择同一份权重")
        seen.add(path)
        weights[ref] = item
        stamps[ref] = stamp
    identity = {"model": _files(parts), "adapters": stamps}
    count *= len(variants)
    summary = {"count": count, "iterations": count * sample["steps"], "variants": variants,
               "source": {**label, "weights": weights},
               "confirm": fingerprint([form, cfg, identity, weights])}
    request = {"local": identity, "config": cfg, "sample": form["sample"], "variants": variants}
    return summary, request


def resolve(roots, request, cfg, model, *, emit=None):
    """Re-resolve aliases inside the worker. No paths or adapter settings from the client."""
    expected = request["local"]
    parts = model.resolve(cfg["model"], full=True, acquire=False, emit=emit)
    require(_files(parts) == expected["model"], "底模文件发生变化，请重新核对")
    weights = {}
    for ref, stamp in expected["adapters"].items():
        _, _, weights[ref] = _weight(roots, ref, model, parts, expected=stamp)
    request["weights"] = weights
    return parts


def register(app, trials, library):
    base = "/api/v1/sampling"
    gate = BoundedSemaphore()

    def checked(form):
        require(not trials.store.closing and not trials.store.operation and not trials.store.active_count(),
                "设备有任务，请在队列空闲后重试", status=409)
        require(gate.acquire(blocking=False), "正在核对另一组采样参数，请稍后重试", status=409)
        try:
            return prepare(library, form)
        finally:
            gate.release()

    @app.get(base)
    def history():
        return trials.history("")

    @app.post(base + "/preview")
    def preview(body: dict):
        return checked(body)[0]

    @app.post(base, status_code=202)
    def start(body: dict):
        require(set(body) == {"plan", "confirm"}, "请先核对本次出图设置")
        summary, request = checked(body["plan"])
        return trials.launch("", body, summary, body["plan"]["device"], request)

    @app.get(base + "/{job}")
    def current(job: str, progress: bool = False):
        return trials.get("", job, progress=progress)

    @app.post(base + "/{job}/cancel")
    def cancel(job: str):
        return trials.get("", job, stop=True)

    @app.get(base + "/{job}/images/{index}")
    def picture(job: str, index: int):
        return trials.picture("", job, index)

    @app.post(base + "/{job}/images/{index}/favorite")
    def favorite(job: str, index: int, body: dict):
        return trials.favorite("", job, index, body)

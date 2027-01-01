"""Read a granted file or a verified task artifact. No device or model acquisition."""

from threading import BoundedSemaphore

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError, fingerprint, plain_path, read_json
from lp_trainer.identity import snapshot_defaults
from lp_trainer.models.scope import limited_to, verify
from lp_trainer.weight_tools import inspect_adapter

from . import assets
from .errors import Problem, require
from .inspection import authorized
from .library_content import model_config
from .weight_copy import destination


def _source(store, roots, body):
    if "ref" in body:
        require("run_id" not in body and "asset" not in body, "请选择一个权重来源")
        return plain_path(roots.resolve(body["ref"], ("restore", "output", "models"))), {}
    key, asset = body.get("run_id"), body.get("asset")
    require(isinstance(key, str) and isinstance(asset, str), "请先选择任务和已导出的权重")
    _, record, path = assets.source(store, key, asset, ("exports",))
    return path, record


def _local(roots, payload):
    if isinstance(payload, dict):
        # A stale text encoder, tokenizer or VAE must not prevent DiT-only checks.
        payload = {k: v for k, v in payload.items() if k not in ("model.text_encoder", "model.tokenizer", "model.vae")}
    cfg = model_config(roots, payload)
    model = REGISTRY.resolve(cfg).model
    with limited_to(authorized(roots)):
        plan = model.plan(cfg["model"], transformer_only=True)
        verify(plan)
        paths = plan.sources["transformer"]
        require(paths and all(p.is_file() for p in paths), "未找到完整的本地 DiT，请检查路径组或选择标准结构")
        part = model.inspect_transformer(paths)
    return model, part


def _recorded(store, key, path):
    saved = read_json(plain_path(path.parent.parent / "resolved.json"))
    require(saved.get("run_id") == key, "训练记录与权重来源不同，请核对任务", status=409)
    cfg = snapshot_defaults(store.snapshot(key)["config"])
    return REGISTRY.resolve(cfg), cfg, saved["components"]


def _initialization(selection, cfg, parts, path):
    # Match the actual initialization contract in addition to checking the
    # subset of base layers a rendering tool could patch.
    try:
        selection.adapter.check_source(path, selection.model)
        selection.layout(cfg, parts, weights=path)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"compatible": False, "detail": str(exc)[:384]}
    return {"compatible": True, "detail": "通过该任务导出的层、形状、算法与 Alpha 校验"}


def analyze(store, roots, body):
    require(not store.closing, "服务正在退出")
    path, asset = _source(store, roots, body)
    reference = body.get("reference", "run" if asset else "auto")
    require(isinstance(reference, str), "核对目标无效")
    config = strict = None
    if reference == "run":
        require(asset, "请从任务产物中选择权重")
        selection, cfg, parts = _recorded(store, body["run_id"], path)
        model = selection.model
        strict = selection, cfg, parts
        target = model.id
        if model.architecture == "moss_image":
            config = parts["transformer"]["config"]
    elif reference == "local":
        model, part = _local(roots, body.get("model"))
        target = model.id
        if model.architecture == "moss_image":
            config = part["config"]
    else:
        target = "" if reference == "auto" else reference
        require(reference == "auto" or target in REGISTRY.models, "请选择已有的底模结构")
    analysis = inspect_adapter(path, target, transformer=config, verified_digest=asset.get("sha256"))
    report = analysis.report
    if reference in ("local", "run"):
        report["model"]["reference"] = reference
    if strict and report["compatible"]:
        report["initialization"] = _initialization(*strict, path)
    if asset.get("inspect_only"):
        report["conversions"] = {}
        analysis.plans.clear()
        report["notes"].append("此历史产物仅可检查。")
    report["signature"] = fingerprint([str(path), report["sha256"], report["model"], report["layers"],
                                       report["conversions"]])
    return path, analysis


def convert(store, roots, body):
    path, analysis = analyze(store, roots, body)
    require(not store.closing and analysis.report["signature"] == body.get("signature"),
            "权重或核对目标发生变化，请重新检查", status=409, code="stale")
    target = destination(roots, body.get("destination"), body.get("name"))
    try:
        return analysis.convert(path, target, body.get("format"), analysis.report["sha256"])
    except FileExistsError as exc:
        raise Problem("已有同名权重，请更换名称或目录", status=409) from exc


def register(app, store, roots):
    # Large adapters are streamed. Do not queue multiple scans on a training disk.
    gate = BoundedSemaphore()

    def handle(body, *, save=False):
        require(gate.acquire(blocking=False), "另一个权重正在检查或转换，请稍后重试", status=409)
        try:
            if save:
                return convert(store, roots, body)
            return analyze(store, roots, body)[1].report
        except (UserError, Problem):
            raise
        except (KeyError, IndexError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise Problem("无法核对文件或底模规格，请检查来源及所选的核对目标") from exc
        finally:
            gate.release()

    @app.post("/api/v1/weights/inspect")
    def inspect_weight(body: dict):
        return handle(body)

    @app.post("/api/v1/weights/convert")
    def convert_weight(body: dict):
        return handle(body, save=True)

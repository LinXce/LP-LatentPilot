"""A process exit code, a completion receipt and a verified archive are distinct."""

from pathlib import Path

from lp_trainer.control import STAGES
from lp_trainer.files import UserError, plain_path, read_json, sha256
from lp_trainer.report import summarize_run

from .assets import seal
from .documents import verify_documents
from .processes import job


def receipt(store, key, stage, directory):
    row = store.get(key)
    base = job(store.home, key)
    exit_info = read_json(plain_path(base / (stage + ".exit.json")))
    if exit_info != {"stage": stage, "run_id": key, "code": 0}:
        raise UserError("阶段退出记录不匹配")
    info = read_json(plain_path(base / "control" / (stage + ".done.json")))
    path = (
        directory / "result.json"
        if stage == "train"
        else directory / "cache" / stage.removeprefix("cache-") / "index.json"
    )
    required = {
        "v": 1,
        "run_id": key,
        "stage": stage,
        "base_model": row["base_model"],
        "adapter": row["adapter"],
        "sha256": sha256(plain_path(path)),
    }
    if info != required or type(info.get("v")) is not int or read_json(path).get("run_id") != key:
        raise UserError(f"任务或阶段的完成凭据不匹配 {stage}")


def verified_report(store, key):
    row = store.get(key)
    if not row["directory"]:
        return None
    directory = plain_path(Path(row["directory"]))
    if not (directory / "resolved.json").is_file():
        return None
    report = summarize_run(directory)
    if (
        report.get("run_id") != key
        or report.get("total_steps") != row["plan"]["total_steps"]
        or any(report.get(k) != row[k] for k in ("base_model", "adapter"))
    ):
        raise UserError("结果与提交任务不匹配")
    if not report.get("artifacts_checked"):
        raise UserError("任务产物尚未完成核验")
    verify_documents(directory, store.snapshot(key), report)
    return seal(key, directory, report)


def finish(store, key, actor, *, stopped=False, error="", recover=False):
    store.verifying(key, actor)
    report = None
    state = "failed"
    try:
        report = verified_report(store, key)
        if report and (report["integrity"] != "verified" or report["issues"]):
            raise UserError("；".join(report["issues"]) or "产物不完整")
        if not error and report and report["status"] == "completed":
            directory = Path(store.get(key)["directory"])
            for stage in STAGES:
                receipt(store, key, stage, directory)
            state = "succeeded"
        elif not error and (stopped or (report and report["status"] == "stopped")):
            state = "stopped"
        elif recover:
            state = "interrupted"
            error = error or "监管已结束，缺少完整执行凭据。请从已核验的产物新建任务"
        else:
            error = error or "未取得完整的任务结果"
    except Exception as exc:
        error = f"{error} {exc}".strip()
    store.finish(key, actor, state, error, report)

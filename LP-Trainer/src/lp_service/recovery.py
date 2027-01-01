"""Read-only, evidence-based recovery hints. Nothing here starts a job or removes a cache."""

import json
import re
import uuid

from safetensors import SafetensorError

from lp_trainer.checkpoint import inspect_only, inspect_state
from lp_trainer.files import plain_path, sha256

from .assets import checkpoint_records, item_path, root
from .errors import Problem, require
from .store import FINAL

# Classify specific errors before matching a stage or an incidental path.
_CASES = (
    ("disk", r"disk full|disk quota|no space left|errno 28\b|winerror 112\b|空间不足|磁盘已满",
     "磁盘空间可能不足", "查看输出盘和缓存盘的可用空间。可先更换保存目录或在存储管理中核对可清理的缓存，保留最近的完整检查点。"),
    ("engine", r"引擎已更新|旧保存点|协议不兼容|版本不兼容|引擎版本不一致",
     "引擎或检查点版本有变化", "核对快照中的底模、算法与参数。复制工作流后重新预检，核对引擎默认值。旧格式只支持查看时可用导出权重初始化。"),
    ("host", r"defaultcpuallocator|paging file|页面文件|主内存|内存分配失败|cannot allocate memory",
     "系统内存可能不足", "检查可用内存和分页文件，减少内存缓存、预取及编码批量。显存卸载也要占用系统内存。"),
    ("vram", r"cuda.*alloc.*fail|\boom\b|out of memory|显存不足|显存溢出|显存不够|可用显存.*不足",
     "可能超出显存预算", "先关闭占用同一显卡的程序。若仍不足，可开启极低显存模式或减小批量。采样阶段出错时，优先降低采样尺寸。"),
    ("state", r"保存点|检查点|resume\.state|完整恢复|完整续训|数据游标",
     "续训条件或检查点需要核对", "核对底模、数据、精度、原训练目标和优化器。文件不完整时，在产物中选择更早的可用检查点，或用导出权重重新开始。"),
    ("cache", r"缓存|cache[-_/ ](?:text|latent)|encoding cache",
     "编码缓存需要检查", "核对编码模型和数据文件。可为新草稿指定独立缓存目录重新编码，旧缓存保持不变。"),
    ("dataset", r"数据集|训练样本|图片|图像文件|文本标签|标签文件|字幕文件|data\.|caption|dataset|cannot identify image",
     "数据集读取或配置异常", "核对目录、子目录开关、图像和同名文本标签，再从数据集节点预览。数据内容变化会影响完整续训。"),
    ("model", r"模型|底模|权重|分片|分件|safetensors|vae\b|tokenizer|transformer|model\.",
     "模型或权重需要检查", "先在模型管理检查本地分件和路径组。对照缺失或校验失败的文件重新绑定，保留原文件，重新预检。"),
    ("nonfinite", r"\bnan\b|\binf\b|非有限|不再有限|溢出|not finite|non.finite",
     "出现非有限数值", "先核对报错位置、输入数据和训练精度。若更新时损失或梯度异常，可尝试较小的学习率，避免直接沿用损坏的状态。"),
    ("asset", r"损坏|校验失败|校验不通过|哈希不匹配|sha256|digest mismatch|corrupt",
     "文件完整性检查失败", "根据错误里的文件名检查源文件。保留原件，用可验证的副本替换引用，避免继续使用未通过核验的权重。"),
    ("path", r"未绑定|丢失|找不到|不存在|授权|拒绝访问|permission denied|no such file|not found",
     "文件路径可能已失效", "检查盘符和授权目录是否可用。重新绑定原路径或在草稿中改选路径，预检会再次核对实际文件。"),
)


def diagnose(text, device=""):
    evidence = str(text)[:4096]
    for code, pattern, title, help_text in _CASES:
        if re.search(pattern, evidence, re.I):
            if code == "vram" and device == "cpu":
                code, _, title, help_text = _CASES[2]
            return {"kind": code, "title": title, "help": help_text}
    return None


def _change(kind, cfg, roots):
    runtime = cfg.get("runtime", {})
    if kind == "vram" and runtime.get("device") == "cuda" and not runtime.get("low_vram"):
        return {"key": "runtime.low_vram", "value": True, "restart": True,
                "label": "开启极低显存模式，保留原批量和学习率。引擎将接管显存卸载与 VAE 分块。"}
    if kind == "nonfinite":
        lr = cfg.get("training", {}).get("learning_rate")
        if type(lr) in (float, int) and lr >= 2e-12:
            return {"key": "training.learning_rate", "value": lr / 2, "restart": True,
                    "label": f"将基础学习率从 {lr:g} 降到 {lr / 2:g}，其余优化器参数不变。"}
    if kind == "cache":
        path = roots.default_cache("encoding") / ("retry-" + uuid.uuid4().hex[:12])
        return {"key": "runtime.cache_dir", "value": roots.reference(path, ("cache",), exists=False),
                "restart": False, "label": "用独立的编码缓存目录重建缓存，需额外磁盘空间。"}
    return None


def _memory_options(cfg, stage):
    """Offer individual, explicit adjustments. Never silently combine changed hyperparameters."""
    rt, args = cfg["runtime"], cfg["training"]
    if rt.get("device") != "cuda":
        return
    if stage in ("cache-latents", "cache-text"):
        if stage == "cache-latents" and not rt.get("vae_encode_cpu"):
            yield dict(key="runtime.vae_encode_cpu", value=True, restart=True,
                       label="改用 CPU 编码图像，增加系统内存用量。")
        name = "vae_batch_size" if stage == "cache-latents" else "text_encoder_batch_size"
        n = rt.get(name, 1)
        if n > 1:
            yield dict(key="runtime." + name, value=1, restart=True,
                       label=f"将编码批量从 {n} 减至 1，保持训练微批不变。")
        return
    if not rt.get("low_vram") and not rt.get("auto_offload") and not rt.get("offload_blocks"):
        yield dict(key="runtime.auto_offload", value=True, restart=True,
                   label="允许引擎根据可用显存自动卸载模型层，可能降低速度。")
    if not args.get("gradient_checkpointing", True):
        yield dict(key="training.gradient_checkpointing", value=True, restart=True,
                   label="开启梯度重算，反向传播时重新计算部分激活。")
    if rt.get("ffn_chunk_rows", -1) not in range(1, 513):
        from lp_trainer.kernels.settings import validate_requests

        try:
            validate_requests({**cfg, "runtime": {**rt, "ffn_chunk_rows": 512}})
        except (KeyError, ValueError):
            pass
        else:
            yield dict(key="runtime.ffn_chunk_rows", value=512, restart=True,
                       label="将 FFN 分块设为 512 行，减少中间激活，可能增加重算。")
    size = args.get("batch_size", 1)
    if size > 1:
        yield dict(key="training.batch_size", value=max(1, size // 2), restart=True,
                   label=f"将微批从 {size} 减至 {size // 2}，保留梯度累积次数。有效批量、每轮步数和训练结果可能变化。")


def _recheck(store, row, report):
    """Only opening recovery performs I/O. Stop at the newest intact resumable state."""
    choices = sorted((c for c in report.get("checkpoints", []) if c.get("id")
                      and c.get("sha256") and c["step"] < row["plan"]["total_steps"]),
                     key=lambda c: -c["step"])
    skipped = []
    for item in checkpoint_records(store, row, choices):
        if item.get("inspect_only"):
            continue
        try:
            folder = item_path(root(store, row), "checkpoints", item["path"])
            if sha256(plain_path(folder / "manifest.json")) == item["sha256"]:
                state = inspect_state(folder)
                if not inspect_only(state) and (state["run_id"], state["step"]) == (row["id"], item["step"]):
                    return {"id": item["id"], "step": item["step"], "skipped": skipped}
        except (Problem, ValueError, OSError, TypeError, KeyError, SafetensorError):
            pass
        skipped.append(item["step"])
    return {"id": None, "skipped": skipped}


def resume_changes(store, comp):
    """Show changed settings without exposing old paths, captions or arbitrary text."""
    groups = comp.branch.groups.get("state")
    origin = groups[0].get("origin") if groups else None
    if not origin:
        return []
    from .previous import previous_settings

    try:
        prior = store.snapshot(origin["run_id"])["config"]
    except Problem as exc:
        if exc.status == 404:
            # A retained file binding can survive removal of its old settings.
            return []
        raise
    changes = []
    for key, section in comp.cfg.items():
        if key in ("resume", "components") or not isinstance(section, dict):
            continue
        previous = previous_settings(key, prior.get(key, {}), section)
        for field, current in section.items():
            if field not in previous or previous[field] == current:
                continue
            change = {"key": f"{key}.{field}"}
            if all(type(x) in (float, int, bool) for x in (current, previous[field])):
                change.update(before=previous[field], after=current)
            changes.append(change)
    return changes


def advise(store, roots, key):
    row = store.get(key)
    require(row["status"] in FINAL, "请先等待任务结束并完成核验", status=409)
    report = row.get("result") or {}
    guard = (report.get("metrics") or {}).get("disk_guard")
    with store.connection() as db:
        if guard:
            warning = db.execute(
                """SELECT data FROM events WHERE run=? AND kind='warning'
                   AND json_extract(data,'$.code')='disk_guard' ORDER BY seq DESC LIMIT 1""", (key,)).fetchone()
        events = db.execute(
            """SELECT kind,data FROM events WHERE run=? AND kind IN ('error','sample_error')
               ORDER BY seq DESC LIMIT 8""", (key,)).fetchall()
    errors = [json.loads(e["data"]).get("message", "") for e in events if e["kind"] == "error"]
    sample = next((json.loads(e["data"]).get("message", "") for e in events if e["kind"] == "sample_error"), "")
    evidence = [*errors, row.get("error"), *report.get("issues", [])]
    reasons = [str(value)[:1200] for value in evidence if value]
    found = None
    for text in reasons:
        if found := diagnose(text, row["device"]):
            break
    if guard:
        found = {"kind": "disk", "title": "输出盘接近预留值，训练已停止",
                 "help": "先腾出空间，或在新草稿中更换输出位置、核对「输出盘预留」。预检通过后再恢复队列。"}
        message = json.loads(warning["data"]).get("message") if warning else None
        text = message or "输出盘剩余空间触发了预留保护，引擎已在更新边界停止训练。"
    if not found and row["status"] == "succeeded" and (sample or (report.get("metrics") or {}).get("sample_errors")):
        found = {"kind": "sample", "title": "训练已完成，部分采样未生成",
                 "help": "先查看已核验的权重。核对采样提示词、尺寸和显存后，可用权重单独出图，无需重跑训练。"}
        text = sample
    if not found:
        found = {"kind": "other", "title": "核对中断位置和可用文件",
                 "help": "查看末尾日志和任务快照。优先尝试最近的完整检查点，缺少检查点时可用已核验的权重初始化。"}
        text = reasons[0] if reasons else ""
    event = next((json.loads(e["data"]) for e in events if e["kind"] == "error"), {})
    stage = event.get("stage") or row.get("stage", "")
    result = {**found, "evidence": str(text)[:1200], "stage": stage}
    if found["kind"] in ("cache", "nonfinite", "vram") and row["status"] != "succeeded":
        try:
            cfg = store.snapshot(key)["config"]
            patch = _change(found["kind"], cfg, roots)
            options = [patch] if patch else []
            if found["kind"] == "vram":
                options.extend(_memory_options(cfg, stage))
            if options:
                result.update(change=options[0], alternatives=options[1:])
            result["from_state"] = bool(cfg.get("resume", {}).get("state"))
        except (Problem, OSError, ValueError, KeyError):
            result["help"] += " 请核对任务快照和授权目录。"
    if row["status"] != "succeeded" and report.get("checkpoints"):
        result["resume_check"] = _recheck(store, row, report)
    return result

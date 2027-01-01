"""Create an isolated, reproducible experiment from a native MOSS Base TOML."""
import csv
import json
from pathlib import Path
import tomllib

from lp_trainer import __version__, config
from lp_trainer.files import fingerprint, plain_path, sha256, write_json
from lp_trainer.validation import preflight

from schedule import build

ARMS = {"A": ("a", "original"), "B": ("b", "original"),
        "C": ("b", "alternate"), "D": ("b", "local"),
        "C0": ("a", "alternate"), "D0": ("a", "local")}
# Width-4 block detail fraction of base velocity MSE near sigma .75
# in the original exploratory measurements. Fixed before running any arm.
REFERENCE_FRACTION = .89
EXTRA_DETAIL = .10
TIMES = (600, 875, 990)
EVAL_SEED = 960317


def table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(cfg):
    c, t, d, a = (cfg[k] for k in ("components", "training", "data", "lora"))
    if c["base_model"] != "moss_image_base" or c["adapter"] != "lora" or a.get("dora"):
        raise ValueError("本实验只支持 MOSS-Image Base 普通 LoRA")
    if any(cfg["resume"].values()) or a.get("down_init", "kaiming") != "kaiming":
        raise ValueError("实验必须从底模重新初始化，不能使用历史权重或检查点")
    if (t["batch_size"] != 1 or t["gradient_accumulation_steps"] != 1
            or t["loss"] != "mse" or t["weighting"] != "none" or t["time_shift"] != 1
            or t["timestep"] != "moss" or t.get("stages") or t.get("extra_steps")
            or t.get("max_batch_tokens") or t.get("dynamic_batch_size") or t.get("token_bucketing")):
        raise ValueError("此对照要求单图单更新、原生 MOSS 时间步、无位移和未加权 MSE")
    if (d["caption_format"] != "text" or d.get("subsets") or d["repeats"] != 1
            or d["weight"] != 1 or d["flip"] or d["caption_dropout"] or d.get("alpha_mask")
            or d.get("mask_directory") or d.get("regularization", "off") != "off"
            or d.get("slider_mode", "off") != "off" or d.get("validation_only")
            or cfg["runtime"].get("text_encoder_batch_size", 1) != 1):
        raise ValueError("实验限一个图文目录，每图每轮一次，不支持翻转、蒙版、正则化或文字丢弃")
    if cfg["sample"].get("enabled") or not cfg["model"]["offline"]:
        raise ValueError("实验不自动出图或联网")


def sample_key(rows):
    return fingerprint([[s[k] for k in ("image", "image_hash", "caption_hash", "bucket", "crop", "prompt")]
                        + [s.get("validation", False)] for s in rows])


def arm_config(cfg, root, arm):
    from copy import deepcopy
    child = deepcopy(cfg)
    child["output"].update(directory=str(root / arm), parent="", name="moss-style-" + arm)
    return child


def short_texts(path, samples):
    if not path:
        return {}
    parsed = json.loads(path.read_text("utf-8-sig"))
    texts = {}
    for i, row in enumerate(samples):
        if row.get("validation"):
            continue
        val = parsed.get(row["image_hash"])
        if not isinstance(val, str) or not val.strip() or len(val) >= len(row["prompt"]) or "\n" in val:
            raise ValueError(f"缺少有效内容短句，请检查图号 {i+1}")
        texts[str(i+1)] = val.strip()
    return texts


def create(source: Path, root: Path, *, arms, epochs, split, seed, plan_seed, short_path=None,
           expected_data=None, train_seed=None, reference=None):
    if not arms or len(arms) != len(set(arms)) or any(k not in ARMS for k in arms):
        raise ValueError("实验组未指定、重复或无效")
    if not (1 <= epochs <= 400 and 0 <= split < 1):
        raise ValueError("需要 1～400 个完整轮次和有效的留出比例")
    source = source.resolve(strict=True)
    root = plain_path(root)
    if root.exists():
        raise FileExistsError(f"拒绝复用实验目录 {root}")
    raw = tomllib.loads(source.read_text("utf-8-sig"))
    raw.setdefault("model", {}).update(offline=True, cache_dir=str(root / "models"))
    raw["sample"] = {"enabled": False, "prompts": []}
    raw.setdefault("output", {}).pop("parent", None)
    raw["output"].update(directory=str(root / arms[0]), name="moss-style-" + arms[0], export_ema=False)
    t = raw.setdefault("training", {})
    t.pop("max_steps", None)
    t.update(max_epochs=epochs, checkpoint_at_end=False, checkpoint_every=0,
             checkpoint_every_epochs=0, checkpoint_minutes=0, save_every=0)
    if train_seed is not None:
        t["seed"] = train_seed
    raw["data"].update(validation_split=split, validation_seed=seed, validation_every=0, validation_limit=0)
    runtime = raw.setdefault("runtime", {})
    cache = runtime.get("cache_dir")
    runtime["cache_dir"] = str(root / "encoding")
    cfg = config.parse(raw, source.parent, base_model="moss_image_base", adapter="lora")
    validate(cfg)
    checked = preflight(cfg, acquire=False, token_report=True)
    samples = checked.samples
    train = [s for s in samples if not s.get("validation")]
    holdout = [s for s in samples if s.get("validation")]
    if (split and not holdout) or len(train) < 2 or len(set(s["image_hash"] for s in samples)) != len(samples):
        raise ValueError("需至少两张训练图，不能有重复内容或多分辨率副本")
    digest = sample_key(samples)
    if expected_data and expected_data != digest:
        raise ValueError("图文内容、裁切、顺序或留出组已改变，拒绝按历史方案继续")
    pinned = json.loads(reference.read_text("utf-8-sig")) if reference else None
    if pinned and sha256(source) != pinned["copy_sha256"]:
        raise ValueError("原始实验配置已改变，需重新核对参照")
    texts = {}
    if any(ARMS[a][1] == "alternate" for a in arms):
        if not short_path:
            raise ValueError("C 组需要独立的短句映射")
        texts = short_texts(short_path, samples)
        if len(texts) != len(train):
            raise ValueError("短句映射不完整")
        alt_rows = [dict(samples[int(i)-1], prompt=text) for i,text in texts.items()]
        long_rows = [dict(samples[int(i)-1]) for i in texts]
        for group in (alt_rows, long_rows):
            checked.selection.model.measure_tokens(cfg, checked.parts, group, bind=True)
        if any(a["text_tokens"] > b["text_tokens"] for a,b in zip(alt_rows,long_rows,strict=True)):
            raise ValueError("备选短句占用更多 Token，请先检查分词")
    channels = checked.parts["transformer"]["config"]["latent_channels"]
    rows, summary = build(samples, cfg["training"], channels, checked.selection.model.stride, plan_seed)
    summary.update(held_out=[i+1 for i, s in enumerate(samples) if s.get("validation")],
                   steps_per_epoch=len(train), warmup=checked.plan.warmup_steps,
                   source_sha256=sha256(source), engine=__version__, sample_key=digest,
                   split_seed=seed, plan_seed=plan_seed, train_seed=cfg["training"]["seed"],
                   schedule_key=fingerprint(rows), arms=list(arms), short_key=fingerprint(texts),
                   initial_comparison="base", probe_times=list(TIMES), probe_seed=EVAL_SEED,
                   local_extra=EXTRA_DETAIL, local_reference=REFERENCE_FRACTION,
                   reference_id=pinned["source"] if pinned else None,
                   source_engine=pinned["version"] if pinned else None,
                   export_interval=cfg["training"]["save_every_epochs"])
    root.mkdir(parents=True, exist_ok=False)
    if not split and pinned and pinned.get("history_sha256"):
        history = reference.with_name("v2-history.csv")
        if sha256(history) != pinned["history_sha256"]:
            raise ValueError("历史训练事件已改变")
        with history.open(encoding="utf-8-sig") as f:
            recorded = list(csv.DictReader(f))
        if len(rows) == len(recorded) and train_seed is None:
            if any((p["step"], p["image"], p["a"]) != (int(h["step"]), int(h["image"]), int(h["ts"]))
                   for p,h in zip(rows,recorded,strict=True)):
                raise ValueError("原生图序及时间步与历史训练复原记录不一致")
            table(root / "historical.csv",recorded)
    table(root / "schedule.csv", rows)
    table(root / "split.csv", [{"id": i+1, "role": "holdout" if s.get("validation") else "train",
                                "image": s["image"], "sha256": s["image_hash"],
                                "text_sha256": s["caption_hash"], "bucket": "x".join(map(str,s["bucket"]))}
                               for i, s in enumerate(samples)])
    table(root / "coverage.csv", [{"upper": b["upper"], "count": b["total"],
                                   **{k+"_"+stat: v for k in ("a", "b") for stat,v in b[k].items()}}
                                  for b in summary["bands"]])
    if texts:
        write_json(root / "short.json", texts, replace=False)
    write_json(root / "design.json", summary, replace=False)
    # Explicitly a sidecar. It cannot be mistaken for a runnable native experiment TOML.
    spec = dict(config=cfg, source_cache=str((source.parent / cache).resolve()) if cache else "",
                source=str(source), design=summary, rows=rows, short=texts, reference=pinned)
    write_json(root / "experiment.json", spec, replace=False)
    return spec

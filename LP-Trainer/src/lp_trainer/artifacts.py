"""Read a run's committed outputs without opening its original models or dataset."""

from dataclasses import dataclass
from pathlib import Path

from .checkpoint import STATE_VERSION, inspect_state
from .components import registry
from .files import UserError, fingerprint, plain_path, read_json, validate_name
from .identity import (
    EXECUTION,
    check_metadata,
    historical_execution,
    inspect_components,
    settings_digest,
    snapshot_config,
    verify_identity,
)
from .plan import cursor, training_plan
from .snapshots import read_inputs


@dataclass(frozen=True)
class Archive:
    directory: Path
    info: dict
    config: dict
    target: int
    batches: int

    @property
    def run_id(self):
        return self.info["run_id"]

    @property
    def identity(self):
        return self.info["identity"]

    @property
    def ids(self):
        return inspect_components(self.identity)

    @property
    def selection(self):
        return registry.REGISTRY.resolve(self.config)

    @classmethod
    def open(cls, directory):
        root = plain_path(directory)
        info = read_json(plain_path(root / "resolved.json"))
        validate_name(info.get("run_id"), "run_id")
        identity = info.get("identity")
        check_metadata(identity, info, inspect_only=True)
        legacy = historical_execution(identity)
        if legacy:
            inputs = read_json(plain_path(root / "inputs.json"))
            if "conditions" not in inputs and inputs.get("digest") != fingerprint(inputs["samples"]):
                raise UserError("早期数据清单摘要不符")
            if "conditions" in inputs:
                inputs = read_inputs(root, info)
        else:
            inputs = read_inputs(root, info)
        if "parts_digest" in info and info["parts_digest"] != fingerprint(info["components"]):
            raise UserError("模型文件清单与记录不符")
        cfg = info["config"] if legacy else snapshot_config(info)
        if not legacy:
            digests = {k: v["digest"] for k, v in info["components"].items()}
            data = fingerprint([inputs["samples"], inputs["conditions"].get("empty"), inputs["tag_csv"]])
            if (settings_digest(cfg) != identity["settings"] or data != identity["data"]
                    or identity["components"] != digests):
                raise UserError("训练设置、数据清单或模型摘要不匹配")
        args = cfg["training"]
        if legacy:
            args = {"max_epochs": 0, "warmup_steps": 0, **args}
        samples = inputs["samples"]
        if legacy:
            samples = [{"repeats": 1, **s} for s in samples]
        plan = training_plan(args, samples)
        return cls(root, info, cfg, plan.total_steps, plan.batches)

    def checkpoint(self, folder):
        state = inspect_state(folder)
        step = state["step"]
        if (state["run_id"] != self.run_id or folder.name != f"step_{step:08d}"
                or step > self.target):
            raise UserError(f"保存点不属于该任务或步数不符 {folder.name}")
        if state["identity"] != self.identity:
            verify_identity(state["identity"], self.identity)
        if state["identity"]["execution"] == EXECUTION and state["state_version"] == STATE_VERSION:
            args = self.config["training"]
            if (state["epoch"], state["offset"]) != cursor(step, self.batches,
                                                           args["gradient_accumulation_steps"]):
                raise UserError("保存点的数据游标不符")
            if state["optimizer_name"] != args["optimizer"] or state["ema"] != bool(args["ema_window"]):
                raise UserError("保存点的优化器或 EMA 与任务设置不符")
        return state


def inspect_only(state):
    return state["state_version"] != STATE_VERSION or state["identity"].get("execution") != EXECUTION

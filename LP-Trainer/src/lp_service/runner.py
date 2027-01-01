"""A non-GPU supervisor owns the device across a bounded sequence of compatible tasks."""

import os
import sys
import time
import uuid
from pathlib import Path

from lp_trainer.control import STAGES
from lp_trainer.files import UserError, exclusive_lock, lock_held, plain_path

from .events import collect
from .outcome import finish, receipt
from .processes import job, locks, spawn
from .store import Store, owned, status
from .submission import allocate
from .train_lane import TrainLane


def stage_process(store, key, actor, record, stage, lane=None):
    folder = job(store.home, key)
    plan = record["plan"]
    if stage == "train" and plan.get("pending"):
        # Preparation has now verified the tokenizer and exact bucket sizes.
        plan = store.get(key)["plan"]
        if plan.get("pending"):
            raise UserError("模型补齐后未能确认训练计划，已停止启动")
    log = plain_path(folder / (stage + ".log"))
    problem = ""
    token = uuid.uuid4().hex
    with log.open("xb") as output:
        child = lane.start(store, key, actor, record, token) if lane and stage == "train" else None
        if child is None:
            child = spawn("worker", store.home, key, actor, output, stage=stage, token=token)
    with log.open("rb") as stream:
        try:
            while True:
                done = child.poll() is not None
                error = collect(store, key, actor, stage, plan, stream, finished=done)
                problem = error or problem
                if done:
                    break
                time.sleep(0.12)
        finally:
            child.wait()
    if child.returncode not in (0, 130):
        raise UserError(problem or f"{stage} 异常退出，代码 {child.returncode}")
    return child.returncode


def run_stages(store, key, actor, lane=None):
    record = store.snapshot(key)
    if store.state(key) == "stopping":
        finish(store, key, actor, stopped=True)
        return
    directory = allocate(store, key, record)
    stopped = False
    for i, stage in enumerate(STAGES):
        if not store.begin_stage(key, actor, stage if i else "prepare", directory=str(directory)):
            stopped = True
            break
        if stage_process(store, key, actor, record, stage, lane) == 130:
            stopped = True
            break
        receipt(store, key, stage, directory)
    finish(store, key, actor, stopped=stopped)


def dispatch(store, key, actor):
    device = store.get(key)["device"]
    primary, secondary = locks(device)
    lane = TrainLane()
    claimed = False
    try:
        with exclusive_lock(primary):
            if lock_held(secondary):
                raise UserError("上一阶段工作进程还没有退出")
            claimed = True
            try:
                while True:
                    directory = job(store.home, key)
                    directory.mkdir(exist_ok=True)
                    with exclusive_lock(directory / "supervisor.lock"):
                        with store.connection() as db:
                            owned(db, key, actor)
                        run_stages(store, key, actor, lane)
                    successor = lane.claim(store, key)
                    if not successor:
                        return
                    key, actor = successor
            finally:
                lane.close()
    except Exception as exc:
        if not claimed and isinstance(exc, UserError):
            with store.connection(True) as db:
                state = owned(db, key, actor)["status"]
                status(db, key, "stopped" if state == "stopping" else "queued", actor="", stage="")
        elif store.state(key) in ("starting", "running", "stopping", "verifying"):
            finish(store, key, actor, error=str(exc))


if __name__ == "__main__":
    dispatch(Store(Path(sys.argv[1]), initialize=False), sys.argv[2], os.environ.pop("LP_ACTOR"))

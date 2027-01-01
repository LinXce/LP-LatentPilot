"""A single revisioned command per run, handled between optimizer updates."""

import json
import sqlite3
import time

from lp_trainer.files import UserError

from .errors import require
from .store import append, dump, owned


def initial():
    return dict(revision=0, paused=False, stop_step=None, pending="", message="")


def publish(db, key, info, command=None):
    info["revision"] += 1
    db.execute("INSERT OR REPLACE INTO live_controls(run,info,command) VALUES (?,?,?)",
               (key, dump(info), dump(command) if command else None))
    append(db, key, "live", {"live": info, "message": info["message"]})


def submit(store, key, body):
    require(type(body.get("revision")) is int, "请刷新训练控制状态")
    action = body.get("action")
    require(action in ("pause", "continue", "save", "sample", "stop_at", "clear", "park"),
            "未知训练操作")
    with store.connection(True) as db:
        row = db.execute("""SELECT r.status,stage,plan,progress,engine,c.info FROM runs r
                          LEFT JOIN live_controls c ON c.run=r.id WHERE r.id=?""", (key,)).fetchone()
        from lp_trainer import __version__

        require(row and not store.closing and row["status"] == "running" and row["stage"] == "train"
                and row["engine"] == __version__, "此任务当前无法接受训练控制", status=409)
        info = json.loads(row["info"]) if row["info"] else initial()
        require(info["revision"] == body["revision"] and not info["pending"],
                "操作已提交或控制状态已变化，请刷新后重试", status=409)
        plan = json.loads(row["plan"])
        step = json.loads(row["progress"])["step"] if row["progress"] else 0
        step = max(step, info.get("step", 0))
        require(step < plan["total_steps"], "已到达训练目标", status=409)
        command = {"action": action}
        if action in ("pause", "continue"):
            require(info["paused"] == (action == "continue"), "暂停状态已变化", status=409)
        if action == "park":
            require(step > 0, "请等第一次更新完成后再保存并暂停", status=409)
            from .store import status

            db.execute("INSERT OR REPLACE INTO options VALUES('paused','1')")
            status(db, key, "stopping")
            return
        if action == "stop_at":
            end = body.get("step")
            require(type(end) is int and step < end <= plan["total_steps"], "停止位置须在当前步之后且位于计划内")
            command["step"] = end
        if action == "sample":
            prompt = body.get("prompt", "")
            require(isinstance(prompt, str) and len(prompt) <= 16384 and "\0" not in prompt, "临时提示词无效")
            command["prompt"] = prompt.strip()
            if not command["prompt"]:
                cfg = json.loads(db.execute("SELECT data FROM submissions WHERE id=?", (key,)).fetchone()[0])
                require(cfg["config"]["sample"]["prompts"], "未配置采样提示词，请填写临时提示词")
        info.update(pending=action, message="等待当前更新或采样结束")
        publish(db, key, info, command)


def register(app, store):
    @app.post("/api/v1/runs/{key}/live")
    def dispatch(key: str, body: dict):
        submit(store, key, body)
        return store.get(key)


class Boundary:
    """The worker owns this read connection. No transaction survives a step or a render."""

    def __init__(self, store, key, actor, connection):
        self.store, self.key, self.actor, self.connection = store, key, actor, connection

    @staticmethod
    def retry(run, error):
        if run.stopping():
            return False
        if (getattr(error, "sqlite_errorcode", 0) & 255) in (sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_BUSY):
            time.sleep(.1)
            return True
        # A broken database must not leave a paused worker holding the GPU forever.
        run.emit("warning", message=f"训练控制不可用，将尝试在当前步保存并停止。{str(error)[:300]}")
        run.interrupted = True
        return False

    def __call__(self, run, step, save, preview):
        while True:
            try:
                row = self.connection.execute(
                    "SELECT info,command FROM live_controls WHERE run=?", (self.key,)).fetchone()
            except sqlite3.DatabaseError as exc:
                # Do not discard pending commands or step past a pause if Windows locks the file.
                if not self.retry(run, exc):
                    return
                continue
            if not row or run.stopping():
                return
            info = json.loads(row["info"])
            if row["command"]:
                info["step"] = step
                message = self.apply(info, json.loads(row["command"]), step, save, preview)
                self.acknowledge(run, info, message)
                if run.stopping():
                    return
            if info["stop_step"] and step >= info["stop_step"]:
                run.interrupted = True
                return
            if not info["paused"]:
                return
            time.sleep(.10)

    def acknowledge(self, run, info, message):
        # Retrying a write must never repeat an expensive user operation.
        while not run.stopping():
            try:
                with self.store.connection(True) as db:
                    current = owned(db, self.key, self.actor)
                    if current["status"] != "running":
                        return
                    info.update(message=message, pending="")
                    publish(db, self.key, dict(info))
                return
            except sqlite3.DatabaseError as exc:
                if not self.retry(run, exc):
                    return

    @staticmethod
    def apply(info, command, step, save, preview):
        action = command["action"]
        if action == "pause":
            info["paused"] = True
            return f"第 {step} 步已暂停，模型仍在内存中"
        if action == "continue":
            info["paused"] = False
            return f"已从第 {step} 步继续训练"
        if action == "stop_at":
            if command["step"] < step:
                return f"目标已过，未更改停止计划。当前第 {step} 步"
            info["stop_step"] = command["step"]
            return f"将在第 {command['step']} 步后停止"
        if action == "clear":
            info["stop_step"] = None
            return "已取消提前停止"
        if action == "save":
            try:
                save()
            except (UserError, OSError, RuntimeError, ValueError) as exc:
                return f"第 {step} 步立即保存未全部完成，请核对输出目录和可用空间。{str(exc)[:300]}"
            return f"第 {step} 步权重和续训检查点已保存"
        if action == "sample":
            try:
                return preview(command["prompt"])
            except (UserError, OSError, RuntimeError, MemoryError, ValueError) as exc:
                return f"临时采样失败，训练状态已保留。{str(exc)[:320]}"
        raise UserError("未知训练控制指令")

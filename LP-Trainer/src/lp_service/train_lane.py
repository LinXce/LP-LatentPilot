"""A bounded, private train worker. The supervisor keeps normal per-job stages and receipts."""

import gc
import json
import os
import re
import sqlite3
import sys
import threading
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from lp_trainer.files import UserError, lock_held, plain_path

from .processes import job, spawn
from .run_management import ORDER

_LIMIT = 4


def reuse_key(record):
    cfg, identity = record["config"], record["identity"]
    runtime = cfg["runtime"]
    if (not runtime.get("reuse_base") or runtime.get("low_vram") or cfg["resume"]["state"]
            or record["plan"].get("pending") or identity["model"]["missing"] or not identity["hashes"]):
        return None
    return (identity["engine"], cfg["components"]["base_model"], identity["hashes"],
            cfg["training"]["precision"], runtime["base_storage"], runtime["device"], runtime["compute_mode"])


def following(store, record):
    """Peek only. Claim again transactionally after success, never jump an incompatible head."""
    current = reuse_key(record)
    if current is None or not lock_held(store.home / "service.lock"):
        return None
    try:
        with store.connection() as db:
            if store.paused(db):
                return None
            row = db.execute(f"SELECT id FROM runs WHERE status='queued' ORDER BY {ORDER} LIMIT 1").fetchone()
        if row and reuse_key(store.snapshot(row[0])) == current:
            return row[0]
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
        # A broken *next* snapshot must not fail a valid running task.
        return None
    return None


class Completion:
    def __init__(self, lane, token):
        self.returncode = None
        self.thread = threading.Thread(target=self._read, args=(lane, token), daemon=True)
        self.thread.start()

    def _read(self, lane, token):
        stream = lane.process.stdout
        try:
            # Native libraries can also print to the underlying OS handle.
            prefix = ("[LP_DONE]" + token + " ").encode()
            while chunk := stream.readline(8192):
                if prefix in chunk:
                    code, keep = json.loads(chunk.partition(prefix)[2])
                    if not keep:
                        lane.next_key = None
                    self.returncode = code
                    return
        finally:
            if self.returncode is None:
                lane.next_key = None
                self.returncode = 2

    def poll(self):
        return self.returncode

    def wait(self):
        self.thread.join()
        return self.returncode


class TrainLane:
    process = next_key = None
    count = 0

    def start(self, store, key, actor, record, token):
        self.count += 1
        self.next_key = following(store, record) if self.count < _LIMIT else None
        if self.process is None and not self.next_key:
            return None
        try:
            if self.process is None:
                self.process = spawn("train_lane", store.home, key, "", sys.stderr, pipe=True)
            command = json.dumps([key, actor, token, bool(self.next_key)]) + "\n"
            self.process.stdin.write(command.encode())
            self.process.stdin.flush()
        except OSError as exc:
            # Never blindly retry after a command might have reached the child.
            raise UserError(f"训练进程通信失败，请检查任务日志 {exc}") from exc
        return Completion(self, token)

    def claim(self, store, key):
        if not self.next_key or store.state(key) != "succeeded" or not lock_held(store.home / "service.lock"):
            return None
        if self.process.poll() is None and (actor := store.claim(self.next_key)):
            following_key, self.next_key = self.next_key, None
            return following_key, actor
        return None

    def close(self):
        if self.process is not None:
            with self.process:
                self.process.stdin.close()


def serve(home):
    from lp_trainer.models.frozen_reuse import Slot, queued

    from .worker import run

    slot = Slot()
    for line in sys.stdin:
        key, actor, token, keep = json.loads(line)
        if type(keep) is not bool or not all(re.fullmatch("[a-f0-9]{32}", x) for x in (key, actor, token)):
            raise UserError("队列训练命令不完整")
        os.environ.update(LP_ACTOR=actor, LP_STAGE_TOKEN=token)
        log = plain_path(job(home, key) / "train.log")
        with log.open("a", buffering=1, encoding="utf8") as output, redirect_stdout(output), redirect_stderr(output):
            with queued(slot, keep):
                code = run(home, key, "train")
            ready = bool(keep and code == 0 and slot.size)
            if ready:
                import torch

                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    # cuBLAS handles keep small workspaces beyond empty_cache.
                    live = torch.cuda.memory_allocated()
                    ready = live <= 64 * 2**20
                    print(f"底模复用检查，回收后 CUDA 已分配 {live} B，保留进程 {ready}")
        print("[LP_DONE]" + token, json.dumps([code, ready]), flush=True)
        if not ready:
            return


if __name__ == "__main__":
    serve(Path(sys.argv[1]))

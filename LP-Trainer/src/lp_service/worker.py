"""One isolated managed CLI stage. An orphan can still receive an addressed stop."""

import os
import sqlite3
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from lp_trainer.cli import main
from lp_trainer.control import STAGES
from lp_trainer.files import exclusive_lock, plain_path, write_json
from lp_trainer.models.scope import limited_to
from lp_trainer.runtime import event

from .documents import publish_documents
from .errors import require
from .inspection import check_data, check_inputs, check_plan
from .live import Boundary
from .processes import job, locks
from .resources import authorized
from .store import Store, owned
from .submission import verify_config


def stop_watcher(store, key, stage, token, folder, done):
    while not done.is_set():
        try:
            if store.state(key) == "stopping":
                write_json(
                    folder / "control" / "manager.stop",
                    {"v": 1, "run_id": key, "stage": stage, "token": token},
                )
                return
        except (OSError, ValueError, sqlite3.Error):
            pass
        done.wait(0.25)


def execute(store, key, stage, actor, token):
    require(stage in STAGES and len(token) == 32, "阶段启动身份不正确")
    with store.connection() as db:
        row = owned(db, key, actor)
        expected = "prepare" if stage == STAGES[0] else stage
        require(row["stage"] == expected and row["status"] in ("running", "stopping"), "阶段已被替换")
    record = store.snapshot(key)
    directory = plain_path(Path(store.get(key)["directory"]))
    roots, file = verify_config(store, key, record, directory)
    folder = job(store.home, key)
    args = [
        stage,
        "--managed",
        "--run-id",
        key,
        "--config",
        str(file),
        "--control-dir",
        str(folder / "control"),
    ]
    identity = record["identity"]
    if identity.get("resume") and stage == STAGES[0]:
        args.extend(["--resume-sha256", next(iter(identity["resume"].values()))])
    done = threading.Event()
    watcher = threading.Thread(
        target=stop_watcher, args=(store, key, stage, token, folder, done), daemon=True
    )

    def stage_ready(run):
        if stage == "train":
            run.boundary = Boundary(store, key, actor, connection)
        if stage == STAGES[0] and record.get("documents"):
            publish_documents(run, key, directory, record)

    def verify(checked):
        check_inputs(identity, checked)
        if stage == STAGES[0] and record["approved"] and (record["plan"].get("pending") or checked.state):
            store.confirm_plan(key, actor, asdict(checked.plan), checked.state["step"] if checked.state else 0)

    watcher.start()
    try:
        with store.connection() as connection, limited_to(
            authorized(roots),
            lambda plan: check_plan(identity, plan, record["approved"]),
            verify,
            lambda rows, tags: check_data(identity, rows, tags),
        ):
            code = main(args, stage_ready=stage_ready)
    finally:
        done.set()
        watcher.join(timeout=1)
    write_json(folder / (stage + ".exit.json"), dict(run_id=key, stage=stage, code=code), replace=False)
    return code


def run(home, key, stage):
    try:
        store = Store(Path(home), initialize=False)
        actor = os.environ.pop("LP_ACTOR")
        folder = job(store.home, key)
        device = store.get(key)["device"]
        with exclusive_lock(locks(device)[1]), exclusive_lock(folder / "worker.lock"):
            return execute(store, key, stage, actor, os.environ["LP_STAGE_TOKEN"])
    except Exception as exc:
        event(key, "error", stage=stage, message=str(exc), error_type=type(exc).__name__)
        return 2


if __name__ == "__main__":
    sys.exit(run(*sys.argv[1:]))

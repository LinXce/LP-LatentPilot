"""Offline fault injection in a fresh temporary home, using only generated tiny models."""

import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_service.checks import Checks
from lp_service.native import import_native
from lp_service.resources import Roots
from lp_service.scheduler import Scheduler
from lp_service.store import FINAL, Store
from lp_service.submission import submit
from lp_trainer.files import read_json
from tests.fixtures import tiny_pipeline


def until(test, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if value := test():
            return value
        time.sleep(0.08)
    raise TimeoutError("waiting for a generated QA job")


def check(p):
    source = tiny_pipeline(p).read_text(encoding="utf8")
    (p / "runs").mkdir()
    roots = Roots(
        p / "home", [("imports", p), ("data", p / "data"), ("models", p / "model"), ("output", p / "runs")]
    )
    store = Store(roots.home)
    scheduler = Scheduler(store)
    checks = Checks(roots)

    def queue(content=source):
        flow = import_native(roots, content, roots.reference(p, ["imports"]))
        request = dict(flow=flow, target="train", request_id=uuid.uuid4().hex)
        key = checks.begin(request)["id"]
        until(lambda: checks.get(key)["view"]["state"] != "checking")
        assert checks.get(key)["view"]["state"] == "ready"
        request["check_id"] = key
        return submit(store, checks, request)

    def final(key):
        scheduler.wake.set()
        until(lambda: store.state(key) in FINAL)
        return store.get(key)

    scheduler.start()
    try:
        for file in (p / "data/0.txt", p / "model/transformer/model.safetensors"):
            store.pause(True)
            key = queue()
            info = file.stat()
            data = file.read_bytes()
            try:
                file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                os.utime(file, ns=(info.st_atime_ns, info.st_mtime_ns))
                store.pause(False)
                row = final(key)
                assert row["status"] == "failed" and row["progress"] is None, row["error"]
                assert "变化" in row["error"] and not (Path(row["directory"]) / "resolved.json").exists()
                print("PASS changed bytes, same name, time and size", file.suffix, row["error"])
            finally:
                file.write_bytes(data)
        key = queue(
            source.replace("max_steps = 4", "max_steps = 8000").replace("save_every = 2", "save_every = 0")
        )
        scheduler.wake.set()
        until(lambda: (store.get(key)["progress"] or {}).get("step", 0) > 2)
        # Only this test's own Popen object, after verifying job and worker ownership.
        supervisor = scheduler.active
        assert supervisor and supervisor.args[-1] == key and store.get(key)["stage"] == "train"
        supervisor.terminate()
        supervisor.wait(timeout=5)
        store.control(key, "stop")
        row = final(key)
        assert row["status"] == "stopped" and row["result"]["integrity"] == "verified", row
        result = read_json(Path(row["directory"]) / "result.json")
        events = store.events(key, limit=1000)
        steps = [e["step"] for e in events if e["event"] == "progress"]
        assert steps == list(range(1, result["step"] + 1))
        assert steps[-1] == row["progress"]["step"] == row["result"]["checkpoints"][-1]["step"]
        print("PASS supervisor lost, orphan stopped and journal recovered, exact step", result["step"])
    finally:
        scheduler.close()
        checks.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="lp-recovery-") as temporary:
        check(Path(temporary).resolve())

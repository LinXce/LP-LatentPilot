"""Single dispatcher for a service home. No automatic retries of interrupted stages."""

import logging
import threading
import time

from lp_trainer.files import exclusive_lock, lock_held, plain_path

from .events import recover_events
from .outcome import finish
from .processes import job, occupied, spawn


class Scheduler:
    def __init__(self, store):
        self.store = store
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="dispatch", daemon=True)
        self.active = None

    def start(self):
        self.thread.start()

    def close(self):
        self.closed.set()
        self.wake.set()
        self.thread.join(timeout=5)

    def _loop(self):
        while not self.closed.is_set():
            delay = 2
            try:
                delay = self.tick()
            except Exception:
                logging.exception("dispatcher")
            self.wake.wait(delay)
            self.wake.clear()

    def reconcile(self, item, directory):
        key = item["id"]
        actor = item["actor"]
        try:
            recover_events(self.store, key, actor, directory)
        except (OSError, ValueError) as exc:
            finish(self.store, key, actor, recover=True, error=f"无法恢复阶段日志 {exc}")
        else:
            finish(self.store, key, actor, recover=True)

    def tick(self):
        if self.active and self.active.poll() is None:
            return 0.5
        self.active = None
        item = self.store.schedule()
        if not item:
            return 3
        key = item["id"]
        if item["status"] != "queued":
            directory = job(self.store.home, key)
            # The durable owner changes state while holding its own lock. A dead
            # supervisor may leave a worker. Wait for that worker as well.
            if any(lock_held(directory / f) for f in ("supervisor.lock", "worker.lock")):
                return 0.6
            if time.time() - item["updated"] < 8:
                return 0.5
            if occupied(item["device"]):
                return 1
            directory.mkdir(exist_ok=True)
            with exclusive_lock(directory / "supervisor.lock"), exclusive_lock(directory / "worker.lock"):
                self.reconcile(item, directory)
            return 0.2
        if self.closed.is_set() or occupied(item["device"]):
            return 1
        actor = self.store.claim(key)
        if actor:
            try:
                directory = job(self.store.home, key)
                directory.mkdir(exist_ok=True)
                with plain_path(directory / "supervisor.log").open("ab") as log:
                    self.active = spawn("runner", self.store.home, key, actor, log)
            except Exception as exc:
                self.store.finish(key, actor, "failed", str(exc))
        return 0.4

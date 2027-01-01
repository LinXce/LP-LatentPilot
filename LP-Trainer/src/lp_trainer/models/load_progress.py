"""Cooperative cancellation only while constructing the train-time backbone."""

import time
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar("lp_training_build", default=None)


class LoadStopped(Exception):
    """No optimizer or trainable state exists yet. Exit through the stopped path."""


@contextmanager
def building(run):
    token = _active.set(run)
    try:
        yield
    finally:
        _active.reset(token)


def current():
    return _active.get()


class CopyGuard:
    """Poll on long snapshot copies, without consulting the control file for every tensor."""

    def __init__(self):
        self.poll = getattr(current(), "stopping", None)
        self.deadline = 0

    def __call__(self, *, finish=False):
        if self.poll is None:
            return
        now = time.monotonic()
        if finish or now >= self.deadline:
            if self.poll():
                raise LoadStopped
            self.deadline = now + .15


def track(items, part, kind, select):
    run = current()
    if (run is None or kind != "transformer" or part is not run.parts["transformer"]
            or not hasattr(run, "stopping")):
        return items
    return _progress(run, items, sum(part.get("projection_formats", {}).values()), select)


def _progress(run, items, total, select):
    # Count completed logical projections. An existing QKV file is split
    # before reaching this iterator. No GPU synchronization is required.
    completed = last = 0
    if run.stopping():
        raise LoadStopped
    start = time.monotonic()
    poll, notify = start + .15, start + 2
    if total:
        run.emit("model_loading", completed=0, total=total)
    for row in items:
        yield row
        if total and select(row[0]):
            completed += 1
        del row
        now = time.monotonic()
        if now >= poll:
            if run.stopping():
                raise LoadStopped
            poll = now + .15
        if now >= notify and last < completed <= total:
            run.emit("model_loading", completed=completed, total=total)
            last = completed
            notify = now + 2
    if run.stopping():
        raise LoadStopped
    if total and completed == total and last != total:
        run.emit("model_loading", completed=total, total=total)

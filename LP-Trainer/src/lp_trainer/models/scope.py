"""An optional request-local search boundary. CLI discovery remains unrestricted."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ..files import UserError, plain_path

_SCOPE = ContextVar("model_scope", default=None)


@contextmanager
def limited_to(roots, check_plan=None, check_inputs=None, check_data=None):
    token = _SCOPE.set((tuple(plain_path(Path(r)) for r in roots), check_plan, check_inputs, check_data))
    try:
        yield
    finally:
        _SCOPE.reset(token)


def scoped():
    return _SCOPE.get() is not None


def allowed(path):
    scope = _SCOPE.get()
    if scope is None:
        return True
    try:
        path = plain_path(path)
        return any(path.is_relative_to(root) for root in scope[0])
    except (OSError, ValueError):
        return False


def verify(plan):
    scope = _SCOPE.get()
    if scope is None:
        return
    for files in plan.sources.values():
        for file in files:
            if file.parent != Path(__file__).with_name("profiles") and not allowed(file):
                raise UserError(f"模型文件超出已授权范围 {file.name}")
    if scope[1]:
        scope[1](plan)


def verify_inputs(checked):
    scope = _SCOPE.get()
    if scope and scope[2]:
        scope[2](checked)


def verify_scan(samples, tags):
    scope = _SCOPE.get()
    if scope and scope[3]:
        scope[3](samples, tags)

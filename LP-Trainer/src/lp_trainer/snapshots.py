"""Publish paired input and configuration snapshots with recovery after interruption."""

import os
import shutil

from .data.samples import manifest_digest
from .files import UserError, atomic_file, fingerprint, plain_path, read_json, write_json

_BACKUP = ".inputs.before-refresh.json"


def _verify_inputs(path, data):
    manifest = read_json(plain_path(path))
    if (manifest.get("digest") != manifest_digest(manifest)
            or data.get("inputs_digest", manifest["digest"]) != manifest["digest"]):
        raise UserError("数据清单损坏或上次刷新中断，请核查输入后再用 --refresh")
    return manifest


def read_inputs(directory, data, *, recover=False):
    """Recovery is allowed only under the stage lock on an unstarted run."""
    path = directory / "inputs.json"
    try:
        return _verify_inputs(path, data)
    except (OSError, KeyError, ValueError):
        backup = plain_path(directory / _BACKUP)
        if not recover or not backup.is_file() or not data.get("inputs_digest"):
            raise
        manifest = _verify_inputs(backup, data)
        os.replace(backup, plain_path(path))
        return manifest


def publish(directory, data, inputs, *, refresh=False):
    """resolved.json is the commit point. Keep a byte-exact backup until it commits."""
    config = plain_path(directory / "resolved.json")
    path = plain_path(directory / "inputs.json")
    data = {**data, "inputs_digest": inputs["digest"], "parts_digest": fingerprint(data["components"])}
    if not refresh:
        write_json(path, inputs, replace=False)
        write_json(config, data, replace=False)
        return fingerprint(data)
    previous = read_json(config)
    if "inputs_digest" not in previous:
        # First explicit refresh of a pre-dev7 run. Pin its already verified
        # pair before replacing either file so recovery also works on upgrade.
        previous["inputs_digest"] = _verify_inputs(path, previous)["digest"]
        write_json(config, previous)
    backup = plain_path(directory / _BACKUP)
    with atomic_file(backup) as tmp:
        shutil.copyfile(path, tmp)
    try:
        write_json(path, inputs)
        write_json(config, data)
    except Exception:
        # An atomic rename needs no extra data space, even on a full volume.
        os.replace(backup, path)
        raise
    # Failure to clean up must never turn a published pair into a rollback.
    try:
        backup.unlink(missing_ok=True)
    except OSError:
        pass
    return fingerprint(data)

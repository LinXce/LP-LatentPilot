"""Acceptance-only train worker. Hash actual update inputs and state, without storing tensors."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from lp_trainer.checkpoint import state_header
from lp_trainer.cli import main
from lp_trainer.files import UserError, fingerprint, plain_path, read_json
from lp_trainer.optimizer_spec import slot_layout
from lp_trainer.runtime import offline


def digest(values):
    import torch

    stream = hashlib.sha256()
    for key, tensor in values:
        value = tensor.detach().contiguous()
        stream.update(f"{key} {value.dtype} {tuple(value.shape)} ".encode())
        stream.update(value.reshape(-1).view(torch.uint8).cpu().numpy())
    return stream.hexdigest()


def optimizer_digest(optimizer, params, kind):
    import torch

    def slots():
        for name, p in params.items():
            for key in sorted(slot_layout(kind, p.shape, optimizer.param_groups[0])):
                value = optimizer.state[p][key]
                yield f"{name}/{key}", torch.as_tensor(value) if isinstance(value, int) else value

    summary = digest(slots())
    return fingerprint([summary, optimizer.progress]) if kind == "prodigy" else summary


def rng(generator, device):
    import torch

    values = [("cpu", torch.random.get_rng_state()), ("flow", generator.get_state())]
    if device.type == "cuda":
        values.append(("cuda", torch.cuda.get_rng_state(device)))
    return fingerprint([digest(values), random.getstate()])


def instrument(args):
    offline()
    from lp_trainer import core

    directory = plain_path(args.run_dir)
    binding = read_json(directory / "resolved.json")
    trace = plain_path(args.trace)
    if trace.is_relative_to(directory) or trace.exists():
        raise UserError("请将验证日志写到任务目录外的新文件")
    original = core.update

    # Count completed training updates. Muon has no per-tensor step and
    # Prodigy may skip its internal estimator at the end of a decay curve.
    source = binding["config"]["resume"]["state"]
    step = state_header(Path(source))["step"] if source else 0

    def update(session, params, optimizer, settings, reader, group, device, generator, **kwargs):
        nonlocal step
        before = rng(generator, device)
        result = original(session, params, optimizer, settings, reader, group, device, generator, **kwargs)
        step += 1
        entry = {"step": step, "batches": [list(ids) for ids in group],
                 "lr": optimizer.param_groups[0]["lr"], "loss": result[0], "grad_norm": result[1],
                 "rng_in": before, "rng_out": rng(generator, device),
                 "parameters": digest(params.items()),
                 "optimizer": optimizer_digest(optimizer, params, settings["optimizer"])}
        log.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
        log.flush()
        if args.stop_after and step == args.stop_after:
            # Actual CLI request to this worker. The ordinary update loop makes
            # the commit decision at its next normal boundary.
            subprocess.run([sys.executable, "-B", "-m", "lp_trainer", "stop", "--run-dir", str(directory)],
                           stdin=subprocess.DEVNULL, check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return result

    with trace.open("x", encoding="utf8", newline="\n") as log, patch.object(core, "update", update):
        return main(["train", "--config", str(args.config), "--run-dir", str(directory),
                     "--run-id", binding["run_id"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--stop-after", type=int, help="request a graceful stop during this update")
    raise SystemExit(instrument(parser.parse_args()))

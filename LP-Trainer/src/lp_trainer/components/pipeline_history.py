"""Advisory ordering of already-safe alternatives. Never replay an old placement."""

from pathlib import Path

from .. import __version__
from ..files import fingerprint, plain_path, read_json, write_json


class History:
    def __init__(self, root, identity):
        self.key = fingerprint(identity)
        self.path = Path(root) / "weight-pipeline" / (self.key + ".json")

    def prioritize(self, options):
        try:
            if plain_path(self.path).stat().st_size > 1024:
                return False
            record = read_json(self.path)
        except (OSError, ValueError, RecursionError):
            return False
        if record.get("key") != self.key or type(record.get("keep")) is not bool:
            return False
        for index, item in enumerate(options):
            if record.get("trial") == list(item):
                options.insert(0 if record["keep"] else len(options), options.pop(index))
                return True
        return False

    def save(self, choice, keep):
        try:
            write_json(self.path, dict(key=self.key, trial=list(choice), keep=keep))
        except (OSError, ValueError):
            pass  # A read-only or unavailable cache never invalidates a run.


def history_for(run, device):
    import torch

    from ..kernels.hardware import cuda_driver_version

    cfg, plan = run.cfg, run.resources
    runtime, training = cfg["runtime"], cfg["training"]
    root = runtime.get("cache_dir")
    if not root:
        return None
    props = torch.cuda.get_device_properties(device)
    uuid, driver = getattr(props, "uuid", None), cuda_driver_version()
    if not uuid or not driver:
        return None
    adapter = cfg["components"]["adapter"]
    # Only the hash is stored. Keep different boards, versions, precision,
    # buckets, optimizer and explicit floors independent.
    return History(root, dict(
        gpu=[str(uuid), props.name, props.total_memory, props.major, props.minor, driver],
        software=[__version__, str(torch.__version__), torch.version.cuda],
        model=cfg["components"], adapter=cfg.get(adapter), depth=plan["schedule"]["depth"],
        rows=plan.get("microbatch_token_rows"), blocks=plan["schedule"]["pipeline_blocks"],
        training=[training.get(k) for k in ("optimizer", "batch_size", "gradient_accumulation_steps", "precision",
                                           "adapter_precision")],
        runtime=[runtime.get(k) for k in ("compute_mode", "kernel_mode", "base_storage", "offload_blocks",
                                         "vram_budget_gib", "activation_cache_mib", "adaptive_cache_policy")],
    ))

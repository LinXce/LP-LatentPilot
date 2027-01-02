"""Backwards-compatible LoRA weight entry points for existing callers."""

from .weights import export_weights, initialize_weights

__all__ = ["export_lora", "initialize_weights"]


def export_lora(directory, name, targets, step, run_id, *, component, final=False, ema=None,
                adapter_revision=1, precision="bf16", slider=None, comfy=None, audit=None):
    return export_weights(directory, name, targets, step, run_id, component=component, method="lora",
                          final=final, ema=ema, adapter_revision=adapter_revision, precision=precision,
                          slider=slider, comfy=comfy, audit=audit)

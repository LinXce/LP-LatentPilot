"""Ephemeral text conditions for interactive sampling. Keep the training cache immutable."""

from contextlib import contextmanager

from .files import UserError, fingerprint, unchanged


class PreviewReader:
    def __init__(self, run, sample, device):
        import torch

        self.values = {}
        self.conditions = {}
        run.component.validate_prompts(sample, run.parts)
        prompts = run.component.preview_prompts(sample)
        unique = {}
        for index, text in prompts.items():
            key = fingerprint(text)
            row = {"text": key, "image": f"sample/{index}", "caption": f"sample/{index}", "prompt": text}
            self.conditions[index] = row
            unique[key] = row
        if not unique:
            raise UserError("需要至少一条提示词")
        unchanged(run.parts)
        encoder = run.component.encoder("text", run, device, list(unique.values()))
        for key, row in unique.items():
            if run.stopping():
                raise UserError("已取消采样")
            value = encoder(row)
            if not torch.isfinite(value).all():
                raise UserError("提示词编码包含非有限值")
            self.values[key] = value.detach().cpu()
        for row in self.conditions.values():
            row["text_tokens"] = self.values[row["text"]].shape[0]

    def tensor(self, sample, kind, device):
        if kind != "text":
            raise UserError("试图读取未提供的编码")
        return self.values[sample["text"]].unsqueeze(0).to(device, copy=True)


@contextmanager
def manual(run, session, reader, prompt):
    """Use separate PNG indices even for repeated draws while paused on the same step."""
    import torch

    from .sampling import isolated, sample_for

    original, inputs = run.cfg, run.inputs
    sample = original["sample"]
    scheduled = len(sample["prompts"])
    if prompt:
        options = sample_for(sample, 0) if scheduled else sample
        sample = {**sample, "prompts": [prompt], "width": options["width"], "height": options["height"]}
        if not scheduled:
            sample["guidance"] = 1.
    elif not scheduled:
        raise UserError("请填写临时提示词")
    offset = run.resources.get("manual_next", scheduled)
    run.resources["manual_next"] = offset + len(sample["prompts"])
    run.resources["manual_offset"] = offset
    try:
        # Disabled schedules keep their prompts but do not populate the training cache.
        if prompt or not sample.get("enabled", True):
            run.cfg = {**original, "sample": sample}
            # Constructing encoders can consume RNG state even when every weight is loaded.
            with isolated(session.model, session.device):
                reader = PreviewReader(run, sample, torch.device("cpu"))
            run.inputs = {**inputs, "conditions": reader.conditions}
        yield reader
    finally:
        run.cfg = original
        run.inputs = inputs
        run.resources.pop("manual_offset", None)

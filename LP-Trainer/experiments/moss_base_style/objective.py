"""One run-local wrapper. No global registration or changes to the production engine."""
import hashlib

import torch
from torch.nn import functional as F

from lp_trainer import objectives
from lp_trainer.data.batches import batch
from lp_trainer.files import fingerprint, write_json

from design import ARMS, EXTRA_DETAIL, REFERENCE_FRACTION
from schedule import state_id


def local_mean(error):
    # For the residual energy, the gradient through this orthogonal projection
    # is zero. Detach to avoid CUDA's nondeterministic avg_pool2d backward.
    mean = F.avg_pool2d(error.detach(), 4, stride=4, ceil_mode=True, count_include_pad=False)
    h, w = error.shape[-2:]
    return mean.repeat_interleave(4, -2).repeat_interleave(4, -1)[..., :h, :w]


def components(error):
    """Diagnostic only. Partial edge tiles use their actual area."""
    pooled = local_mean(error)
    global_mean = error.mean(dim=(-2, -1), keepdim=True)
    return (global_mean.square().mean(), (pooled-global_mean).square().mean(),
            (error-pooled).square().mean())


def local_objective(error, timestep):
    raw = error.square().mean()
    if 600 < timestep <= 875:
        detail = (error-local_mean(error)).square().mean()
        return (raw + EXTRA_DETAIL * detail) / (1 + EXTRA_DETAIL * REFERENCE_FRACTION), raw
    return raw, raw


def tensor_digest(params):
    digest = hashlib.sha256()
    for name, param in params.items():
        digest.update(str((name, tuple(param.shape), str(param.dtype))).encode())
        digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def alternative_text(run, arm, mapping):
    """Extra text-only cache entries. Never splice extra images into the epoch."""
    if ARMS[arm][1] != "alternate":
        return {}
    original = run.inputs
    samples = original["samples"]
    keys = run.component.cache_keys(run.cfg, run.parts)
    additions = {}
    for num, text in mapping.items():
        s = samples[int(num)-1]
        if s.get("validation") or not text or len(text) >= len(s["prompt"]):
            raise ValueError("留出图片或无效短句出现在备选文本清单中")
        additions["short_" + num] = dict(image=s["image"], caption=s["caption"],
                                         bucket=s["bucket"], flip=False, prompt=text,
                                         text=fingerprint([*keys.text, text]))
    run.component.measure_tokens(run.cfg, run.parts, list(additions.values()), bind=True)
    originals = [dict(s) for s in samples]
    run.component.measure_tokens(run.cfg, run.parts, originals, bind=True)
    for num in mapping:
        if additions["short_" + num]["text_tokens"] > originals[int(num)-1]["text_tokens"]:
            raise ValueError(f"图号 {num} 的短句比原文占用更多 Token")
    return additions


class Session:
    def __init__(self, native, arm, rows):
        self.native, self.rows = native, rows
        self.schedule, self.variant = ARMS[arm]
        self.position = 0
        self.diagnostics = []

    def __getattr__(self, name):
        return getattr(self.native, name)

    def loss(self, reader, indices, generator):
        row = self.rows[self.position]
        if list(indices) != [row["image"]-1] or row["step"] != self.position+1:
            raise ValueError("实验图序偏离预先登记的训练计划")
        t = row[self.schedule]
        use_short = self.variant == "alternate" and row["short_" + self.schedule]
        raw = None
        if self.variant == "original" and self.schedule == "a":
            # The control uses the native loss, down to its random draws.
            value = self.native.loss(reader, indices, generator)
        else:
            values = self.run.inputs
            if use_short:
                cond = values["conditions"]["short_" + str(row["image"])]
                selected = dict(values["samples"][indices[0]], text=cond["text"])
                values, indices = {"samples": [selected]}, [0]
            data = batch(reader, values, indices, self.device, generator, 0.,
                         keep_lengths=self.native.keep_caption_lengths)
            latent = data["latent"].float()
            opts = self.run.cfg["training"]
            # Draw exactly what the control would have drawn. Only replace time.
            noise, times, _ = objectives.flow_draw(latent.shape, self.device, generator, opts)
            times.fill_(t)
            sigma = times / 1000
            noisy, target = objectives.interpolate(latent, noise, sigma[:, None, None, None])
            pred = self.model(noisy, times, data["context"], context_mask=data["context_mask"]).float()
            if self.variant == "local":
                value, reference = local_objective(pred - target, t)
                raw = reference.detach()
            else:
                value = objectives.velocity_loss(pred, target, sigma, opts, data["mask"], data["weights"])
        if state_id(generator) != row["rng_after"]:
            raise ValueError("实际随机流与原生任务不同，停止本组对照")
        self.position += 1
        self.diagnostics.append((t, use_short, raw))
        return value


class TrialSelection:
    """A wrapper around this Run's Selection instance, never the registry."""
    def __init__(self, native, arm, spec):
        self.native, self.arm, self.spec = native, arm, spec
        self.session = None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def build(self, run, device, *, tokens=None):
        session, adapter = self.native.build(run, device, tokens=tokens)
        self.session = Session(session, self.arm, self.spec["rows"])
        write_json(run.directory / "trial.json", {
            "arm": self.arm, "initial_lora": tensor_digest(adapter.params),
            "model": {k: v["digest"] for k,v in run.parts.items()},
            "schedule": self.spec["design"]["schedule_key"],
            "data": self.spec["design"]["sample_key"],
            "mode": list(ARMS[self.arm]), "experiment_only": True,
        }, replace=False)
        return self.session, adapter

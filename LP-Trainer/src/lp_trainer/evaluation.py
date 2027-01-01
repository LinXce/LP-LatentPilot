"""Fixed, held-out validation on live weights. No updates or shared noise draws."""

import math
import time

import torch

from .data.holdout import validation_indices
from .files import UserError, fingerprint


class Validation:
    def __init__(self, run, session, device):
        self.run, self.session, self.device = run, session, device
        data = run.cfg["data"]
        samples = run.inputs["samples"]
        self.indices = validation_indices(samples, data)
        self.every = data.get("validation_every", 100)
        self.seed = data.get("validation_seed", 42)
        self.seconds = 0.
        self.summary = {}
        if self.indices:
            # Compare the actual encoded inputs and evaluation conditions, not folder names.
            self.signature = fingerprint([
                "validation-v1", run.identity["components"], session.validation_settings(),
                self.seed, [[samples[i].get(k) for k in ("latents", "text", "mask")] for i in self.indices],
            ])
            if data.get("slider_mode") == "paired":
                self.signature = fingerprint(["paired-v1", self.signature, data["slider_strength"],
                                              [samples[i]["negative"]["latents"] for i in self.indices]])

    def due(self, step, target):
        return bool(self.indices) and (step == target or bool(self.every and not step % self.every))

    @torch.no_grad()
    def evaluate(self, reader, step):
        started = notice = time.monotonic()
        devices = [self.device] if self.device.type == "cuda" else []
        model, total = self.session.model, 0.
        training = model.training
        count = len(self.indices)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        try:
            with torch.random.fork_rng(devices=devices):
                model.eval()
                for pos, index in enumerate(self.indices):
                    if self.run.stopping():
                        return {}
                    now = time.monotonic()
                    if not pos or now - notice >= 2.:
                        self.run.emit("validating", step=step, completed=pos, total=count)
                        notice = now
                    value = self.session.validation_loss(reader, index, generator).item()
                    if not math.isfinite(value):
                        raise UserError("验证损失出现非有限值，已中止验证")
                    total += value
        finally:
            model.train(training)
            self.seconds += time.monotonic() - started
        if self.run.stopping():
            return {}
        loss = total / count
        if not self.summary or loss < self.summary["best_validation_loss"]:
            self.summary.update(best_validation_loss=loss, best_validation_step=step)
        self.summary.update(validation_loss=loss, validation_step=step,
                            validation_examples=count, validation_id=self.signature,
                            validation_seconds=round(self.seconds, 4))
        return self.summary.copy()

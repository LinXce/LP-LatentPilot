"""Bidirectional LoRA objectives for velocity-prediction flow models.

Use the same live projections in both directions. Keep each multiplier in
scope through backward so activation checkpoint replay sees the same model.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .data.batches import batch
from .files import UserError
from .methods.scales import frozen_prediction, scaled
from .objectives import flow_draw, interpolate, velocity_loss


@dataclass
class Direction:
    sign: int
    noisy: torch.Tensor
    target: torch.Tensor
    anchor: torch.Tensor | None = None


class Slider:
    def __init__(self, session, adapter):
        self.session = session
        self.model = session.model
        self.run = session.run
        self.device = session.device
        self.data = self.run.cfg["data"]
        self.settings = self.run.cfg["training"]
        self.layers = tuple(adapter.targets.values())
        self.strength = self.data["slider_strength"]
        self.checked_text = False

    def scale(self, multiplier):
        return scaled(self.layers, multiplier)

    @torch.no_grad()
    def teacher(self, noise, times, context, positive, negative):
        """Move noise toward the chosen time using the frozen neutral flow.

        Evaluate all three fields on the SAME state. The teacher has no
        adapter, no dropout and no saved backward activations.
        """
        with frozen_prediction(self.model, self.layers):
            steps = self.data["slider_steps"]
            delta = (times / 1000 - 1) / steps
            x = noise
            for k in range(steps):
                t = (1 + k * delta) * 1000
                x = x + delta[:, None, None, None] * self.model(x, t, context).float()
            center = self.model(x, times, context).float()
            difference = self.model(x, times, positive).float() - self.model(x, times, negative).float()
            offset = difference * self.data["slider_guidance"]
            return (Direction(1, x, center + offset), Direction(-1, x, center - offset))

    def _text(self, reader, indices, generator):
        inputs = self.run.inputs
        sample = inputs["samples"][indices[0]]
        count = len(indices)
        w, h = sample["bucket"]
        stride = self.run.component.stride
        channels = self.run.parts["transformer"]["config"]["latent_channels"]
        noise, times, sigma = flow_draw((count, channels, h // stride, w // stride),
                                        self.device, generator, self.settings)

        def condition(row):
            value = reader.tensor(row, "text", self.device)
            return value.expand(count, -1, -1).contiguous() if count > 1 else value

        context = condition(sample)
        positive, negative = (condition(inputs["conditions"]["slider_" + k]) for k in ("positive", "negative"))
        if not self.checked_text:
            if positive.shape == negative.shape and torch.equal(positive, negative):
                raise UserError("正负提示词的实际文本编码完全相同，请换用底模能区分的描述")
            self.checked_text = True
        if profile := getattr(reader, "profile", None):
            profile.mark("data")
        branches = self.teacher(noise, times, context, positive, negative)
        return branches, times, sigma, context, None

    def _paired(self, reader, indices, generator, validation):
        # Read the shared caption once, including a single caption-dropout
        # decision per pair. Never independently shuffle or noise the two sides.
        inputs = self.run.inputs
        values = batch(reader, inputs, indices, self.device, generator,
                       0. if validation else self.data["caption_dropout"],
                       keep_lengths=self.session.keep_caption_lengths and not validation)
        plus = values["latent"]
        other = [reader.tensor(inputs["samples"][i]["negative"], "latents", self.device) for i in indices]
        minus = other[0] if len(other) == 1 else torch.cat(other)
        noise, times, sigma = flow_draw(plus.shape, self.device, generator, self.settings)
        sides = tuple(Direction(sign, *interpolate(clean.float(), noise, sigma[:, None, None, None]))
                      for sign, clean in ((1, plus), (-1, minus)))
        return sides, times, sigma, values["context"], values["context_mask"]

    def prepare(self, reader, indices, generator, *, validation=False):
        if self.data["slider_mode"] == "paired":
            prepared = self._paired(reader, indices, generator, validation)
        else:
            prepared = self._text(reader, indices, generator)
        if validation or not self.data.get("slider_protect"):
            return prepared
        branches, times, *rest = prepared
        anchor = self._anchor(reader, branches, times)
        return (*branches, *anchor), times, *rest

    @torch.no_grad()
    def _anchor(self, reader, branches, times):
        # One conditioning and one frozen prediction for BOTH signs. Use
        # the midpoint to avoid privileging either image or drawing new RNG.
        row = self.run.inputs["conditions"]["slider_protect"]
        context = reader.tensor(row, "text", self.device)
        if times.numel() > 1:
            context = context.expand(times.numel(), -1, -1).contiguous()
        a, b = branches
        x = a.noisy if a.noisy is b.noisy else torch.lerp(a.noisy, b.noisy, .5)
        with frozen_prediction(self.model, self.layers):
            target = self.model(x, times, context).float()
        return tuple(Direction(sign, x, target, context) for sign in (1, -1))

    @contextmanager
    def loss(self, prepared, side):
        branches, times, sigma, context, mask = prepared
        direction = branches[side]
        if direction.anchor is not None:
            context, mask = direction.anchor, None
        with self.scale(direction.sign * self.strength):
            pred = self.model(direction.noisy, times, context, context_mask=mask)
            observer = getattr(self.model, "observation", None) if direction.anchor is None else None
            loss = velocity_loss(pred.float(), direction.target, sigma, self.settings, observer=observer)
            yield loss if direction.anchor is None else loss * self.data["slider_protect_weight"]

    def validation_loss(self, reader, index, generator):
        prepared = self.prepare(reader, [index], generator, validation=True)
        with self.loss(prepared, 0) as plus:
            result = plus * .5
        with self.loss(prepared, 1) as minus:
            return result + minus * .5

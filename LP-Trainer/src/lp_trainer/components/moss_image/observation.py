"""Optional MOSS training telemetry, bounded by a single optimizer update."""
from math import isfinite

import torch

from .clean_end import CleanEnd


def build(settings):
    if (settings.get("moss_loss_by_noise") or settings.get("moss_residual_interval")
            or settings.get("moss_clean_end", "off") != "off"):
        return Observation(settings)


class Observation:
    def __init__(self, settings):
        self.schedule = CleanEnd(settings) if settings.get("moss_clean_end", "off") != "off" else None
        self.by_noise = settings.get("moss_loss_by_noise", False)
        self.interval = settings.get("moss_residual_interval", 0)
        self.active = self.inspecting = False
        self.losses = []
        self.residuals = []
        self.layers = []

    def begin(self, step, target, *, steps_per_epoch=1, epoch_cursor=None):
        self.active = True
        self.inspecting = bool(self.interval and (step in (1, target) or step % self.interval == 0))
        if self.schedule:
            # Cycle has one half-period per actual epoch. A new dataset can
            # change its length and cut the preceding epoch short. Keep all
            # other noise policies and the diagnostic interval on global steps.
            if self.schedule.periodic and epoch_cursor is not None:
                epoch, update = epoch_cursor
                step = epoch * steps_per_epoch + update + 1
            self.schedule.begin(step, target, steps_per_epoch=steps_per_epoch)

    def state_dict(self):
        if self.schedule and self.schedule.feedback:
            return self.schedule.state

    def restore(self, state):
        if self.schedule and self.schedule.feedback:
            self.schedule.state = state

    def collect(self, per_example, sigma):
        if self.active and (self.by_noise or (self.schedule and self.schedule.feedback)):
            self.losses.append(torch.stack((per_example.detach(), sigma.detach())))

    @torch.no_grad()
    def inspect(self, layer, image):
        # Only image tokens, never padded text. Called outside checkpoint
        # bodies, once per block on the first training pass of the update.
        energy = torch.linalg.vector_norm(image, dim=(0, 1), dtype=torch.float32).square()
        total = energy.sum().clamp_min(1e-20)
        loud = energy.topk(min(energy.numel(), 8))
        maximum = torch.maximum(image.amax().float(), -image.amin().float())
        self.layers.append(layer)
        self.residuals.append(torch.stack((
            maximum, maximum * (image.numel() / total).sqrt(),
            loud.values.sum() / total, loud.indices[0].float(),
        )))

    def finish(self):
        self.active = self.inspecting = False
        stats = {}
        if self.schedule:
            stats["moss_clean_share"] = self.schedule.share
        if self.losses:
            losses, sigma = torch.cat(self.losses, 1)
            self.losses.clear()
            # Four right-closed sigma bands. Aggregate unweighted per-image
            # objectives, not means of unequal microbatches. One tiny host read.
            bins = (sigma * 4).ceil().long().clamp(1, 4) - 1
            mask = torch.arange(4, device=bins.device)[:, None] == bins
            sums, counts = torch.stack(((losses * mask).sum(1), mask.sum(1))).tolist()
            counts = list(map(int, counts))
            if all(map(isfinite, sums)):
                if self.schedule and self.schedule.feedback:
                    self.schedule.observe(sums, counts)
                if self.by_noise:
                    for i, count in enumerate(counts):
                        if count:
                            stats[f"moss_loss_q{i+1}"] = sums[i] / count
                            stats[f"moss_count_q{i+1}"] = count
        if self.residuals:
            rows = torch.stack(self.residuals)
            self.residuals.clear()
            index = rows[:, 1].argmax().view(1)
            values = torch.cat((rows.index_select(0, index)[0], index.float()))
            peak, ratio, top8, channel, position = values.tolist()
            layer = self.layers[int(position)]
            self.layers.clear()
            if all(map(isfinite, (peak, ratio, top8))):
                stats.update(moss_residual_peak=peak, moss_residual_ratio=ratio,
                             moss_residual_top8=min(top8, 1.), moss_residual_layer=int(layer),
                             moss_residual_channel=int(channel))
            else:
                stats["moss_residual_nonfinite"] = True
        return stats

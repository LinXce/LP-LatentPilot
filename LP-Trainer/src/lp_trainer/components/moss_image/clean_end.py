"""MOSS clean-end scheduling on the existing 1..1000 time grid.

This module is also used by CPU-only preflight. No random draw or change to
the training distribution occurs when the schedule is off.
"""
from bisect import bisect_left
from math import cos, floor, isfinite, log, pi
from statistics import NormalDist

from ...files import UserError

_NORMAL = NormalDist()


def clean_table(settings):
    """Conditional native CDF up to the last time with shifted sigma <= 0.5."""
    mu, std = settings["sigma_mu"], settings["sigma_std"]
    cutoff, uniform = settings["sigma_cutoff"], settings["uniform_mix"]
    last = floor(1000 / (1 + settings["time_shift"]) + 1e-10)

    def mass(x):
        return 1. if x >= 1 else _NORMAL.cdf((mu - log((1 - x) / x)) / std)

    ceiling = mass(cutoff)
    if ceiling == 0 and uniform < 1:
        raise UserError("Clean-end 无法对当前截断分布采样，请调整 sigma_cutoff")
    cdf = [(1 - uniform) * mass(i * cutoff / 1000) / (ceiling or 1.) + uniform * i / 1000
           for i in range(1, last + 1)]
    if not cdf or cdf[-1] < 1e-10:
        raise UserError("Clean-end 低噪声概率太小，请调整时间偏移或均匀分布混合率")
    return cdf


def validate(settings, data):
    if settings.get("moss_clean_end", "off") == "off":
        return
    if settings["timestep"] != "moss":
        raise UserError("training.moss_clean_end 需要使用 MOSS 时间步采样")
    if data.get("slider_mode", "off") != "off":
        raise UserError("training.moss_clean_end 暂不用于 Slider 的配对噪声")
    if settings["moss_clean_min"] > settings["moss_clean_max"]:
        raise UserError("training.moss_clean_min 不能超过低噪声占比上限")
    if settings["moss_clean_max"] > 1 - settings["full_noise_prob"] + 1e-12:
        raise UserError("training.moss_clean_max 与纯噪声概率之和不能超过 1")
    if clean_table(settings)[-1] * (1 - settings["full_noise_prob"]) > settings["moss_clean_max"] + 1e-9:
        raise UserError("原生低噪声占比已高于 training.moss_clean_max，请提高上限或关闭 Clean-end")


def validate_state(state, settings):
    """All fields that influence the next draw must be present on adaptive resume."""
    if settings.get("moss_clean_end") != "adaptive":
        if state is not None:
            raise UserError("检查点包含自适应 Clean-end 状态，请匹配原配置")
        return
    valid = (isinstance(state, dict) and state.keys() == {"bias", "previous", "sum", "count", "updates"}
             and type(state["updates"]) is int and 0 <= state["updates"] < settings["moss_clean_window"]
             and type(state["bias"]) in (float, int) and -.1 <= state["bias"] <= .1)
    for key in ("sum", "count", "previous"):
        if valid and key == "previous" and state[key] is None:
            continue
        if valid:
            pair = state[key]
            valid = (isinstance(pair, list) and len(pair) == 2 and all(
                (type(x) is int if key == "count" else type(x) in (float, int)) and 0 <= x <= 1e38 and isfinite(x)
                for x in pair))
    if not valid:
        raise UserError("自适应 Clean-end 的检查点统计缺失或损坏，不能精确续训")


class CleanEnd:
    """Lift the clean share without changing the pure-noise probability.

    Keep the original draw outside the extra mixture. Sample the extra branch
    from the *same* native distribution conditioned on the clean half. Both
    conditional shapes therefore survive the change in frequency.
    """

    def __init__(self, settings):
        self.table = clean_table(settings)
        self.full = settings["full_noise_prob"]
        self.start = max(settings["moss_clean_min"], (1 - self.full) * self.table[-1])
        self.end = settings["moss_clean_max"]
        self.window = settings["moss_clean_window"]
        self.periodic = settings["moss_clean_end"] == "cycle"
        self.feedback = settings["moss_clean_end"] == "adaptive"
        self.state = dict(bias=0., previous=None, sum=[0., 0.], count=[0, 0], updates=0)
        self.begin(1, 1)

    def begin(self, step, target, *, steps_per_epoch=1):
        progress = min(1., (step - 1) / max(target - 1, 1))
        if self.periodic:
            # Use the absolute update cursor. Microbatches, accumulation,
            # resume, and a change in the final target do not shift the phase.
            progress = ((step - 1) % (2 * steps_per_epoch)) / steps_per_epoch
        ramp = (1 - cos(pi * progress)) / 2
        value = self.start + (self.end - self.start) * ramp + self.state["bias"]
        self.share = min(self.end, max(self.start, value))
        native = self.table[-1]
        self.mix = max(0., min(1., (self.share / (1 - self.full) - native) / max(1 - native, 1e-12)))

    def draw(self, uniform):
        # The outer timestep sampler handles the fixed pure-noise atom first.
        if self.mix and uniform() < self.mix:
            return 1 + bisect_left(self.table, uniform() * self.table[-1])
        return None

    def observe(self, sums, counts):
        # React to *relative progress within each half*, never raw magnitudes
        # across unequal sigmas. Sparse windows cannot move the schedule.
        state = self.state
        for i in range(2):
            state["sum"][i] += sum(sums[2*i:2*i+2])
            state["count"][i] += sum(counts[2*i:2*i+2])
        state["updates"] += 1
        if state["updates"] < self.window:
            return
        if min(state["count"]) >= 4:
            current = [s / n for s, n in zip(state["sum"], state["count"])]
            if (previous := state["previous"]) and min(previous) > 1e-10:
                gap = current[0] / previous[0] - current[1] / previous[1]
                delta = max(-.025, min(.025, .1 * gap))
                state["bias"] = max(-.1, min(.1, .85 * state["bias"] + delta))
            state["previous"] = current
        state.update(sum=[0., 0.], count=[0, 0], updates=0)

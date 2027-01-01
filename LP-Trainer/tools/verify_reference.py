"""Read-only numerical checks against trusted local Anima and Kohaku checkouts.

Run with the LP-Trainer interpreter. No reference code enters the training path.
Pass --run-dir for an optional, real BF16 Base comparison on a free CUDA device.
"""

import argparse
import hashlib
import json
import re
import sys
from functools import partial
from importlib import util
from pathlib import Path
from types import ModuleType

import torch

from lp_trainer.cache import Reader
from lp_trainer.files import UserError, read_json, unchanged
from lp_trainer.models.moss import MossDiT, load_dit
from lp_trainer.objectives import timestep
from lp_trainer.run import reopen
from lp_trainer.runtime import offline, select_device
from lp_trainer.sampling import sigmas


def references(anima, kohaku):
    # The only request-level symbol used by the vendored DiT is this constant.
    # Do not load Anima's application-wide catalog or its optional curation tools.
    folder = anima / "library/moss"
    requests = (folder / "requests.py").read_text(encoding="utf8")
    shift = re.search(r"^DEFAULT_SHIFT\s*=\s*([\d.]+)\s*$", requests, re.M)
    if not shift:
        raise UserError("无法确定参考模型的默认 shift")
    constants = ModuleType("library.moss.requests")
    constants.DEFAULT_SHIFT = float(shift[1])
    spec = util.spec_from_file_location("reference_dit", folder / "model.py")
    model = util.module_from_spec(spec)
    prior = sys.modules.get(constants.__name__)
    sys.modules[constants.__name__] = constants
    sys.modules[spec.name] = model
    try:
        spec.loader.exec_module(model)
    finally:
        if prior is None:
            del sys.modules[constants.__name__]
        else:
            sys.modules[constants.__name__] = prior
    # Force the same SDPA backend even if an optional flash-attn build is installed.
    model.flash_attn_func = None
    sys.path.insert(0, str(kohaku / "src"))
    from kohakumoss.diffusion.timestep.moss import moss_pmf
    return model, moss_pmf


def check_steps(anima, pmf):
    count = 0
    for steps in [1, 8, 16, 20, 50, 100, 200]:
        for shift in [0.5, 1., 3., 5., 10.]:
            expected = anima.snapped_sigmas(steps, shift)
            torch.testing.assert_close(sigmas(steps, shift)[:-1], expected, atol=0, rtol=0)
            count += 1
    errors = []
    for mu, std, cutoff, mix, full in [(-1.09, .95, .95, .01, 0.), (0., 1., 1., .1, .03)]:
        settings = dict(sigma_mu=mu, sigma_std=std, sigma_cutoff=cutoff, uniform_mix=mix,
                        full_noise_prob=full)
        expected = pmf(1000, mu, std, cutoff, mix, full)
        rng = torch.Generator().manual_seed(42)
        draws = torch.tensor([timestep(rng, settings) for _ in range(100_000)])
        hist = torch.bincount(draws - 1, minlength=1000) / draws.numel()
        diff = (hist.cumsum(0) - expected.cumsum(0)).abs().max().item()
        if diff > .007:
            raise UserError(f"时间步经验分布偏差超出 0.007，实测 {diff}")
        errors.append(diff)
    return {"exact_grids": count, "max_cdf_errors": errors}


def small(anima):
    config = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=3, latent_channels=8,
                  freq_dim=32, text_dim=48)
    ours = MossDiT(config)
    reference = anima.MOSSImageTransformer(**config)
    reference.load_state_dict(ours.state_dict(), strict=True)
    images = torch.randn(2, 8, 4, 6)
    text = torch.randn(2, 13, 48)
    t = torch.tensor([275., 900.])
    mask = torch.arange(13)[None, :] < torch.tensor([5, 13])[:, None]

    def run(net):
        x, ctx = images.clone().requires_grad_(), text.clone().requires_grad_()
        if net is ours:
            output = net(x, t, ctx, context_mask=mask)
        else:
            output = net(x, t, ctx, encoder_attention_mask=mask).sample
        output.square().mean().backward()
        grads = {k: p.grad for k, p in net.named_parameters()}
        return {**grads, "images": x.grad, "text": ctx.grad, "prediction": output.detach()}

    expected, actual = run(reference), run(ours)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    return {"gradients": len(actual) - 1,
            "max_error": max((actual[k] - expected[k]).abs().max().item() for k in actual)}


def trace(model, predict):
    layers = []

    def capture(module, args, result):
        data = result.contiguous().view(torch.uint8).cpu().numpy()
        layers.append(hashlib.sha256(data).digest())

    hooks = [layer.register_forward_hook(capture) for layer in model.layers]
    try:
        with torch.inference_mode():
            return predict().cpu(), layers
    finally:
        for hook in hooks:
            hook.remove()


def large(anima, directory):
    data = read_json(directory / "resolved.json")
    run = reopen(data["config"], directory, data["run_id"])
    if ((directory / "active.json").exists() or run.cfg["runtime"]["device"] != "cuda"
            or run.parts["transformer"]["quantization"] or len(run.inputs["samples"]) < 2):
        raise UserError("请选择已结束、有两张图片、使用原生浮点底模的 CUDA 任务")
    unchanged(run.parts)
    reader = Reader(run)
    device = select_device(run.cfg)
    part = run.parts["transformer"]
    ours = load_dit(part, device, torch.bfloat16, 0).eval()
    with torch.device("meta"):
        reference = anima.MOSSImageTransformer(
            **{k: v for k, v in part["config"].items() if not k.startswith("_")})
    reference.load_state_dict(ours.state_dict(), strict=True, assign=True)
    reference.eval()
    results = []
    for i, sample in enumerate(run.inputs["samples"][:2]):
        latent, context = reader.load(sample, device)
        t = torch.tensor([[500., 800.][i]], device=device)
        sigma = t / 1000
        x = (1 - sigma) * latent + sigma * torch.randn_like(latent)
        skip = 22 if i else -1

        def predict(x=x, t=t, context=context, skip=skip):
            return reference(x, t, context, skip_layers=[skip] if skip >= 0 else []).sample

        first, trace1 = trace(reference, predict)
        repeated, trace2 = trace(reference, predict)
        if not torch.equal(first, repeated) or trace1 != trace2:
            raise UserError("相同输入的参考实现不可重复")
        current, trace3 = trace(ours, partial(ours, x, t, context, skip_layer=skip))
        matched = sum(a == b for a, b in zip(trace1, trace3, strict=True))
        difference = (first.float() - current.float()).abs().max().item()
        results.append(dict(bucket=sample["bucket"], skip=skip, blocks=len(trace1),
                            exact_blocks=matched, max_error=difference))
        if matched != len(trace1) or not torch.equal(first, current):
            raise UserError(f"BF16 中间结果或输出存在差异 {results[-1]}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anima", type=Path, required=True)
    parser.add_argument("--kohaku", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    offline()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    anima, pmf = references(args.anima.resolve(strict=True), args.kohaku.resolve(strict=True))
    print(json.dumps({"fp32": small(anima), "schedule": check_steps(anima, pmf)}), flush=True)
    if args.run_dir:
        print(json.dumps({"bf16": large(anima, args.run_dir)}), flush=True)


if __name__ == "__main__":
    main()

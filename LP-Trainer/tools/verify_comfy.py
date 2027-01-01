"""Optional integration test. Run with a trusted ComfyUI installation's interpreter.

Uses the real ComfyUI MOSS model and adapter patcher on two cached conditions.
No server, custom nodes, sample files or modifications to the base model.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    folder = args.run_dir.resolve(strict=True)
    source = args.comfy_dir.resolve(strict=True)
    if not (source / "comfy/sd.py").is_file():
        raise ValueError("Specify the root of a trusted local ComfyUI checkout.")
    if args.weights.suffix != ".safetensors":
        raise ValueError("Expected an adapter safetensors file.")
    info = json.loads((folder / "resolved.json").read_text("utf-8"))
    inputs = json.loads((folder / "inputs.json").read_text("utf-8"))["samples"]
    if len(inputs) < 2:
        raise ValueError("At least two cached conditions are required.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    import torch

    # Use the same PyTorch attention backend as the trainer. Only this test
    # process is affected, even if xFormers is installed in the host runtime.
    from comfy.cli_args import args as comfy_args
    from safetensors.torch import load_file
    comfy_args.disable_xformers = True
    comfy_args.use_pytorch_cross_attention = True
    import comfy.sd
    import comfyui_version
    import folder_paths
    import nodes

    file = args.weights.resolve(strict=True)
    folder_paths.add_model_folder_path("loras", str(file.parent), is_default=True)
    if Path(folder_paths.get_full_path_or_raise("loras", file.name)).resolve() != file:
        raise RuntimeError("ComfyUI resolved a different file with the same name")
    loader = nodes.LoraLoaderModelOnly()

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda:0")
    state = {}
    for shard in info["components"]["transformer"]["shards"]:
        if Path(shard).suffix != ".safetensors":
            raise ValueError("Expected safetensors shards.")
        state.update(load_file(shard))
    model = comfy.sd.load_diffusion_model_state_dict(
        state, model_options={"dtype": torch.bfloat16}, disable_dynamic=True)
    if model is None or not isinstance(model.model, comfy.model_base.MOSSImage):
        raise RuntimeError("ComfyUI failed to identify the MOSS model")
    del state

    weights = load_file(args.weights)
    adapter = info.get("adapter", "lora")
    fields = {
        "lora": ["lora_up.weight", "lora_down.weight"],
        "lokr": ["lokr_w1"],
        "loha": ["hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"],
        "boft": ["oft_blocks"],
    }[adapter]
    suffix = "." + fields[0]
    targets = [k.removesuffix(suffix) for k in weights if k.endswith(suffix)]
    expected_layers = json.loads((folder / "training.started").read_text("utf-8"))["layers"]
    if len(targets) != expected_layers or not targets:
        raise RuntimeError("Unexpected adapter target count")
    if adapter == "lora" and info["config"]["lora"].get("dora"):
        fields.append("dora_scale")
    if adapter == "lokr":
        fields += ["lokr_w2_a", "lokr_w2_b"] if info["config"]["lokr"]["rank"] else ["lokr_w2"]
    if set(weights) != {f"{k}.{field}" for k in targets for field in [*fields, "alpha"]}:
        raise RuntimeError("Unexpected adapter keys")
    conditions = []
    for sample in inputs[:2]:
        def get(kind, sample=sample):
            path = folder / "cache" / kind / (sample[kind] + ".safetensors")
            return load_file(path)[kind].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        latent, text = get("latents"), get("text")
        x = (latent + torch.randn_like(latent)) * 0.5
        conditions.append((x, torch.tensor([500.], device=device), text))

    probe = []

    @torch.inference_mode()
    def predict(strength):
        patcher = model
        if strength is not None:
            (patcher,) = loader.load_lora_model_only(model, file.name, strength)
        if strength == 0.0 and patcher is not model:
            raise RuntimeError("Zero-strength node did not bypass the patch")
        if strength:
            mapped = sum(len(v) for v in patcher.patches.values())
            if mapped != expected_layers:
                raise RuntimeError(f"ComfyUI only matched {mapped}/{expected_layers} targets")
        net = patcher.patch_model(device_to=device, force_patch_weights=True).diffusion_model
        try:
            _, layer, _, key = targets[0].split(".")
            modules = net.layers[int(layer)].proj
            weight = modules[key if key in modules else "qkv"].weight.detach()
            if hasattr(weight, "dequantize"):
                weight = weight.dequantize()
            projected = weight.float().cpu().clone()
            if not probe:
                probe.append(projected)
            elif strength:
                # Ignore changes explained solely by the patcher's FP16 cast.
                roundtrip = probe[0].half().to(projected.dtype)
                if torch.equal(projected, probe[0]) or torch.equal(projected, roundtrip):
                    raise RuntimeError("Adapter did not change the selected projection")
            elif not torch.equal(projected, probe[0]):
                raise RuntimeError("Zero strength changed the selected projection")
            return [net(x.clone(), t.clone(), ctx.clone()).float().cpu() for x, t, ctx in conditions]
        finally:
            patcher.unpatch_model(device_to=torch.device("cpu"))
            torch.cuda.empty_cache()

    cold = predict(None)
    reference = predict(None)
    if not all(torch.equal(x, y) for x, y in zip(cold, reference, strict=True)):
        raise RuntimeError("Unpatched model is not repeatable")
    zero = predict(0.0)
    active = predict(1.0)
    again = predict(1.0)
    if not all(torch.equal(x, y) for x, y in zip(active, again, strict=True)):
        raise RuntimeError("Patched model is not repeatable")
    diffs = []
    for a, b, c in zip(reference, zero, active, strict=True):
        delta = (a - c).abs()
        if not torch.equal(a, b) or not torch.isfinite(delta).all() or not torch.any(delta > 0):
            raise RuntimeError(f"Zero max difference {(a - b).abs().max().item()}, "
                               f"active max difference {delta.max().item()}")
        diffs.append({"zero_max": (a - b).abs().max().item(), "one_max": delta.max().item(),
                      "one_mean": delta.mean().item()})
    print(json.dumps({"comfyui": comfyui_version.__version__, "matched": expected_layers, "adapter": adapter,
                      "conditions": diffs}))


if __name__ == "__main__":
    main()

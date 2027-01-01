"""Compare local Anima text-condition tensors. No denoising, downloads or training."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch

from lp_trainer.components.anima.captions import _conditioner, _qwen
from lp_trainer.components.anima.tokens import DualTokenizer
from lp_trainer.components.registry import REGISTRY
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.text_attention import attention_context
from lp_trainer.runtime import offline

PROMPTS = (
    "cat",
    "a blue lighthouse against the evening sky, rocks along the shore",
    "a watercolor of a small red cabin in deep snow",
    "1girl, black hair, hat, facing viewer, soft light",
    "forest",
    "two cats, reading a book, cinematic composition",
    "high contrast monochrome ink illustration",
    "手绘的白色花朵，蓝色的背景",
    "wide angle photograph of a glass building, city skyline",
    "plain white background, soft shadow",
    "sharp eyes, face, extreme close-up",
    "a scene with three people sitting at a cafe, auburn hair, morning sunlight, a tree to the left, bright blue sky",
    "two butterflies over a meadow in summer, soft focus, highly detailed, backlit, warm tones, pale yellow flowers",
    "pixel art, night scene, reflections, glass, neon lights",
    "a brown fox sleeping under a silver tree",
    "sunset",
    "fox",
    "blue",
    "a tiny origami sailboat",
    "black cat on a Persian carpet, 35mm lens, shallow depth of field",
    "flowers, red ribbon, white cape, silver hair, fireflies in the air",
    "水彩，湖泊，黄昏，点点灯火",
    "a quiet mountain town with a single bus on a winding road, blue hour",
    "minimalist ink wash, three sparrows and a willow branch, textured paper",
)


def summary(errors):
    return dict(count=len(errors), median=median(errors), mean=mean(errors), maximum=max(errors))


def measure(net, conditioner, pairs, device):
    outputs = []
    for ids, t5 in pairs:
        embeds = net.embed_tokens(torch.tensor([ids], device="cpu")).to(device)
        with attention_context(device, embeds.size(1)):
            ctx = net(inputs_embeds=embeds, use_cache=False, return_dict=True).last_hidden_state
        result = conditioner(ctx, torch.tensor([t5], device=device), source_attention_mask=None).cpu()
        if not result.isfinite().all():
            raise SystemExit("出现非有限条件向量")
        outputs.append(result.float())
    return outputs


@torch.inference_mode()
def main():
    offline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True, help="原始浮点文本编码器")
    parser.add_argument("--qwen", type=Path, required=True, help="Qwen3 分词器目录")
    parser.add_argument("--t5", type=Path, required=True, help="含 tokenizer.json 的目录")
    parser.add_argument("copies", type=Path, nargs="+", help="按顺序检查已创建的文本副本")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("需要支持 BF16 的 CUDA 设备")
    device = torch.device("cuda", torch.cuda.current_device())
    model = REGISTRY.models["anima"]
    runtime = dict(device="cuda", text_reserve_gib=3, compute_mode="fast_bf16",
                   kernel_mode="auto", vram_budget_gib=11)
    paths = [args.qwen / f for f in ("tokenizer_config.json", "vocab.json", "merges.txt")]
    tok = DualTokenizer(dict(files=[dict(path=str(p)) for p in [*paths, args.t5 / "tokenizer.json"]]))
    pairs = [tok(s) for s in PROMPTS]
    condition = _conditioner(model.inspect_transformer([args.transformer]), device, torch.bfloat16)

    def encode(path, *, reference=False):
        info = model.inspect_text_encoder([path])
        if reference and info.get("quantization"):
            raise SystemExit("请提供未量化的对照文本编码器")
        net = _qwen(info, device, torch.bfloat16, runtime, lambda *a, **kw: None)
        result = measure(net, condition, pairs, device)
        if not reference:
            # The same codes should give bitwise identical conditioning with
            # or without the vector decoders in explicitly accelerated mode.
            for layer in net.modules():
                if isinstance(layer, FrozenProjection):
                    layer.w4_decoder = layer.fp8_decoder = layer.int8_decoder = None
            slow = measure(net, condition, pairs, device)
            if not all(torch.equal(x.view(torch.int32), y.view(torch.int32))
                       for x, y in zip(result, slow, strict=True)):
                raise SystemExit("融合与常规解码输出不一致")
        return result, info["text_projection_formats"]

    reference, _ = encode(args.text, reference=True)
    for i, path in enumerate(args.copies):
        out, profile = encode(path)
        errors = [float((x - y).norm() / y.norm().clamp_min(1.e-12))
                  for x, y in zip(out, reference, strict=True)]
        print(json.dumps(dict(index=i, profile=profile, rel_l2=summary(errors),
                              first16=summary(errors[:16]), extra8=summary(errors[16:]),
                              per_prompt=errors, bitwise_equal=True)), flush=True)


if __name__ == "__main__":
    main()

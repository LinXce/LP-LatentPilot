"""Generate deterministic, non-personal inputs for the standalone acceptance tests."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from lp_trainer.files import plain_path

SIZES = ((1024, 1024), (1248, 832), (832, 1248), (1024, 1024),
         (1248, 832), (832, 1248), (1024, 1024), (1024, 1024))
PALETTE = (
    ("orange", "#ED772F", "pale blue", "#D8EBF6"),
    ("cobalt blue", "#3255BB", "ivory", "#FEF9E5"),
    ("sea green", "#228979", "cream", "#FFF1D5"),
    ("magenta", "#C03779", "pale pink", "#FFE5EE"),
)


# Joint distribution of bucket sizes and text lengths, without real images or captions.
SPEED_LENGTHS = (
    158, 161, 181, 167, 144, 160, 168, 178, 179, 165, 149, 173, 162, 177, 177, 168,
    182, 179, 192, 169, 156, 168, 183, 183, 174, 181, 163, 167, 176, 170, 206, 197,
    209, 215, 213, 195, 193, 187, 184, 205, 196, 209, 195, 301, 241, 205, 241, 195,
    250, 161, 178, 165, 166, 146, 168, 177, 180, 164, 150, 161, 165, 187, 165, 147,
    147, 155, 158, 164, 167, 159, 181, 170, 161, 173, 166, 175,
)


def build_speed(output):
    """Reproduce the 76-item synthetic speed test without loading a model."""
    output = plain_path(output)
    output.mkdir(parents=True, exist_ok=False)
    squares = {20, 26, 50, 51, 52, 53, 57, 59, 60, 65}
    sizes = {10: (1216, 832), 30: (672, 1568), 31: (672, 1568)}
    for i, tokens in enumerate(SPEED_LENGTHS):
        w, h = (1024, 1024) if i in squares else sizes.get(i, (832, 1216))
        canvas = Image.new("RGB", (w, h), (207 + i % 47, 227 - i % 31, 170 + i % 79))
        draw = ImageDraw.Draw(canvas)
        for x in range(i % 29, w, 53 + i % 29):
            draw.line((x, 0, x, h), fill=(49, 87 + i % 50, 129), width=3)
        for y in range(i % 25, h, 46 + i % 29):
            draw.line((0, y, w, y), fill=(99, 123, 130 + i % 70), width=3)
        # With the Base Qwen chat template, each suffix word contributes one
        # token. The template, comma, space and individual digits add the rest.
        title = f"a line drawing of a grid on a plain background, number {i}"
        words = (title + " blue green dark line light square pattern" * 60).split()
        caption = " ".join(words[:tokens - 11 - len(str(i))])
        path = output / f"sample-{i:03d}"
        canvas.save(path.with_suffix(".png"))
        path.with_suffix(".txt").write_text(caption, encoding="utf8")


def build(output):
    output = plain_path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("text", "layout", "single"):
        (output / name).mkdir()
    for i, (width, height) in enumerate(SIZES):
        color, fg, background, bg = PALETTE[i % len(PALETTE)]
        canvas = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(canvas)
        shape = "grid" if i < 4 else "pattern of circles"
        prompt = f"a {color} {shape} on a {background} background"
        pitch = 128 + i * 4
        if i < 4:
            for x in range(pitch // 2, width, pitch):
                draw.line([x, 0, x, height], fill=fg, width=14)
            for y in range(pitch // 2, height, pitch):
                draw.line([0, y, width, y], fill=fg, width=14)
        else:
            for x in range(pitch // 2, width, pitch):
                for y in range(pitch // 2, height, pitch):
                    r = pitch // 3
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=fg)
        layout = {"summary": {"caption": prompt, "meta": ["sfw"]}, "items": []}
        folders = ["text"]
        if i < 7:
            folders.append("layout")
        if i == 0:
            folders.append("single")
        for name in folders:
            path = output / name / f"pattern_{i:02d}"
            canvas.save(path.with_suffix(".png"))
            if name == "layout":
                text = json.dumps(layout, separators=(",", ":"))
                path.with_suffix(".json").write_text(text, encoding="utf8")
            else:
                path.with_suffix(".txt").write_text(prompt, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new test directory")
    parser.add_argument("--speed", action="store_true", help="write 76 mixed-size grids for the speed test")
    args = parser.parse_args()
    (build_speed if args.speed else build)(args.output)

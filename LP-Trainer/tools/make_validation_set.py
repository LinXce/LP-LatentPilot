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
    build(parser.parse_args().output)

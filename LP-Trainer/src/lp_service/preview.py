"""Bounded, on-demand dataset previews. Never persist thumbnails or launch a worker."""

import base64
from io import BytesIO
from itertools import groupby, islice, zip_longest

from PIL import Image

from lp_trainer.data.pixels import processed_image, region_image


def _stage_examples(rows, limit=6):
    """Include the first and last stages, even for a very large first dataset."""
    stages = []
    start = 1
    for end, group in groupby(rows, key=lambda r: r["data_end"]):
        stages.append([{**sample, "data_start": start} for sample in islice(group, limit)])
        start = end + 1
    if len(stages) > limit:
        stages = [stages[i * (len(stages) - 1) // (limit - 1)] for i in range(limit)]
    return [row for batch in zip_longest(*stages) for row in batch if row is not None][:limit]


def thumbnails(rows, check):
    if rows and rows[0].get("text_slider"):
        return []
    if rows and "data_end" in rows[0]:
        rows = _stage_examples(rows)
    if rows and "negative" in rows[0]:
        rows = [{**s, "image_label": f"{sign} {s['image']}"}
                for row in rows[:3] for sign, s in (("−", row["negative"]), ("+", row))]
    items = []
    for sample in rows[:6]:
        check()
        buf = BytesIO()
        with processed_image(sample, limit=256) as thumb:
            if "external_mask" in sample:
                area = region_image(sample).resize(thumb.size, Image.Resampling.BOX)
                if floor := sample.get("mask_floor"):
                    area = area.point(lambda p: round(floor * 255 + p * (1 - floor)))
                dim = Image.blend(thumb, Image.new("RGB", thumb.size, (15, 28, 64)), .72)
                thumb.paste(dim, mask=area.point(lambda p: 255 - p))
            # No original metadata, file URIs, or untrusted image bytes in the response.
            thumb.save(buf, "JPEG", quality=87)
        items.append({
            "jpeg": base64.b64encode(buf.getvalue()).decode("ascii"),
            "name": sample.get("image_label", sample["image"]),
            **{k: sample[k] for k in ("data_start", "data_end", "data_by_epoch", "caption_mode") if k in sample},
            "validation": bool(sample.get("validation")),
            "external_mask": "external_mask" in sample,
            "regularization": sample.get("regularization", "off"),
            "prompt": sample["prompt"][:512] + ("…" if len(sample["prompt"]) > 512 else ""),
            **{k: sample[k] for k in ("size", "bucket", "flip", "alpha_mask", "repeats", "weight")},
        })
    return items

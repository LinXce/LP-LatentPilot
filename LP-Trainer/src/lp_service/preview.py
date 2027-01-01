"""Bounded, on-demand dataset previews. Never persist thumbnails or launch a worker."""

import base64
from io import BytesIO

from PIL import Image

from lp_trainer.data.pixels import processed_image, region_image


def thumbnails(rows, check):
    if rows and rows[0].get("text_slider"):
        return []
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
            "validation": bool(sample.get("validation")),
            "external_mask": "external_mask" in sample,
            "regularization": sample.get("regularization", "off"),
            "prompt": sample["prompt"][:512] + ("…" if len(sample["prompt"]) > 512 else ""),
            **{k: sample[k] for k in ("size", "bucket", "flip", "alpha_mask", "repeats", "weight")},
        })
    return items

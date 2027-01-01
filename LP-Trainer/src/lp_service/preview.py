"""Bounded, on-demand dataset previews. Never persist thumbnails or launch a worker."""

import base64
from io import BytesIO

from lp_trainer.data.samples import processed_image


def thumbnails(rows, check):
    items = []
    for sample in rows[:6]:
        check()
        buf = BytesIO()
        with processed_image(sample, limit=256) as thumb:
            # No original metadata, file URIs, or untrusted image bytes in the response.
            thumb.save(buf, "JPEG", quality=87)
        items.append({
            "jpeg": base64.b64encode(buf.getvalue()).decode("ascii"),
            "name": sample["image"],
            "validation": bool(sample.get("validation")),
            "prompt": sample["prompt"][:512] + ("…" if len(sample["prompt"]) > 512 else ""),
            **{k: sample[k] for k in ("size", "bucket", "flip", "alpha_mask", "repeats", "weight")},
        })
    return items

"""Per-item read-only crop preview, using the exact training shape policy."""

from dataclasses import replace

from lp_trainer.components.registry import REGISTRY
from lp_trainer.config import COMMON_FIELDS, parse_value
from lp_trainer.data.adjustments import changes
from lp_trainer.data.samples import crop_box
from lp_trainer.data.size import SIZE_FIELDS, active_size, image_buckets

from .dataset_media import opened
from .errors import Problem, require


def preview(path, settings):
    require(set(settings) <= {"model", *SIZE_FIELDS, "data.buckets", "data.bucket_step", "position"},
            "未知的预览选项")
    try:
        base = REGISTRY.get(settings.get("model", REGISTRY.default.id))
        active = active_size(settings)
        shape = {}
        for key in (active, "data.buckets", "data.bucket_step"):
            field = COMMON_FIELDS[key]
            if key in ("data.resolution", "data.resolutions", "data.bucket_step"):
                field = replace(field, multiple_of=base.stride)
            shape[key[5:]] = parse_value(key, field, settings.get(key, field.default))
        item = settings.get("position", {})
        require(isinstance(item, dict) and item.keys() <= {"x", "y"}, "裁切位置无效")
        if item:
            changes([{"image": "preview", **item}])
        with opened(path) as (_, width, height):
            outputs = [dict(bucket=[w, h], crop=crop_box(width, height, w, h, item))
                       for w, h in image_buckets(width, height, shape, base.stride, name=path.name)]
        return {"size": [width, height], **outputs[0], "stride": base.stride,
                **({"variants": outputs} if "resolutions" in shape else {})}
    except (OSError, ValueError) as exc:
        raise Problem(str(exc)) from exc

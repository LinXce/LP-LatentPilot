"""Per-item read-only crop preview, using the exact training shape policy."""

from lp_trainer.components.registry import REGISTRY
from lp_trainer.config import COMMON_FIELDS, parse_value
from lp_trainer.data.adjustments import changes
from lp_trainer.data.samples import crop_box
from lp_trainer.data.size import inactive_size, pixel_bucket, pixel_limit

from .dataset_media import opened
from .errors import Problem, require


def preview(path, settings):
    require(set(settings) <= {"model", "data.resolution", "data.megapixels", "data.buckets", "position"},
            "未知的预览选项")
    try:
        inactive_size(settings)
        base = REGISTRY.get(settings.get("model", REGISTRY.default.id))
        active = "data.megapixels" if "data.megapixels" in settings else "data.resolution"
        shape = {}
        for key in (active, "data.buckets"):
            field = COMMON_FIELDS[key]
            shape[key[5:]] = parse_value(key, field, settings.get(key, field.default))
        item = settings.get("position", {})
        require(isinstance(item, dict) and item.keys() <= {"x", "y"}, "裁切位置无效")
        if item:
            changes([{"image": "preview", **item}])
        with opened(path) as (_, width, height):
            w, h = pixel_bucket(width, height, pixels=pixel_limit(shape), buckets=shape["buckets"], stride=base.stride)
        return {"size": [width, height], "bucket": [w, h], "crop": crop_box(width, height, w, h, item),
                "stride": base.stride}
    except (OSError, ValueError) as exc:
        raise Problem(str(exc)) from exc

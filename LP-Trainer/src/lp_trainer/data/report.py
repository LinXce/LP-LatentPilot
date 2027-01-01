"""Privacy-preserving dataset statistics, computed from a single validated scan."""

from collections import Counter


def summarize(samples, data=None):
    slider = {}
    paired = bool(samples and "negative" in samples[0])
    text_only = bool(samples and samples[0].get("text_slider"))
    reserved = set()
    buckets, folders, resolutions = Counter(), Counter(), Counter()
    texts, images = set(), set()
    flips = masks = held = files = training_shapes = 0
    reg = Counter()
    for item in samples:
        if item.get("validation"):
            held += 1
            reserved.add(item["image_hash"])
            folders[item["directory"]] += 0
        else:
            buckets[tuple(item["bucket"])] += item["repeats"]
            folders[item["directory"]] += item["repeats"]
            training_shapes += not item["flip"]
        original = not item["flip"] and not item.get("scale_variant")
        files += original
        texts.add(item["prompt"])
        if not text_only:
            images.add(item["image_hash"])
            if paired:
                images.add(item["negative"]["image_hash"])
            if original and "size" in item:
                resolutions[tuple(item["size"])] += 2 if paired else 1
        flips += item["flip"]
        masks += item["alpha_mask"] or "external_mask" in item
        if item.get("regularization"):
            reg[item["regularization"]] += item["repeats"]
    scales = {}
    if data and data.get("resolutions"):
        scales = dict(training_shapes=training_shapes,
                      merged_shapes=(files - held) * len(data["resolutions"]) - training_shapes)
    if paired:
        slider = dict(slider_mode="paired", pairs=files, training_pairs=files - held,
                      validation_pairs=held, paired_images=2 * files)
        files, held = 2 * files, 2 * held
    elif text_only:
        files = 0
        slider = dict(slider_mode="text", pairs=0, paired_images=0)
        if data:
            texts.update([data["slider_negative"], data["slider_positive"]])
    if slider and data and data.get("slider_protect"):
        texts.add(data["slider_protect"])
        slider["protected"] = True
    longest = max(map(len, texts), default=0)
    return {**slider, **scales, "image_files": files, "unique_images": len(images),
            "training_files": files - held, "validation_files": held,
            "validation_examples": min(len(reserved), (data or {}).get("validation_limit") or len(reserved)),
            "duplicate_files": files - len(images), "flipped_items": flips, "masked_items": masks,
            "unique_captions": len(texts), "longest_caption_chars": longest,
            "examples_per_subset": list(folders.values()),
            "regularization_examples": dict(reg),
            "resolution_count": len(resolutions),
            "resolutions": [{"width":w, "height":h, "files":n}
                            for (w,h),n in resolutions.most_common(50)],
            "buckets": [{"width": w, "height": h, "examples": n}
                        for (w, h), n in sorted(buckets.items())]}

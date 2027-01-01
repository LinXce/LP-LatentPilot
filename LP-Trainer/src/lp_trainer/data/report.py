"""Privacy-preserving dataset statistics, computed from a single validated scan."""

from collections import Counter


def summarize(samples, data=None):
    reserved = set()
    buckets, folders, resolutions = Counter(), Counter(), Counter()
    texts, images = set(), set()
    flips = masks = longest = held = 0
    for item in samples:
        if item.get("validation"):
            held += 1
            reserved.add(item["image_hash"])
            folders[item["directory"]] += 0
        else:
            buckets[tuple(item["bucket"])] += item["repeats"]
            folders[item["directory"]] += item["repeats"]
        texts.add(item["prompt"])
        images.add(item["image_hash"])
        if not item["flip"] and "size" in item:
            resolutions[tuple(item["size"])] += 1
        flips += item["flip"]
        masks += item["alpha_mask"]
        longest = max(longest, len(item["prompt"]))
    files = len(samples) - flips
    return {"image_files": files, "unique_images": len(images),
            "training_files": files - held, "validation_files": held,
            "validation_examples": min(len(reserved), (data or {}).get("validation_limit") or len(reserved)),
            "duplicate_files": files - len(images), "flipped_items": flips, "masked_items": masks,
            "unique_captions": len(texts), "longest_caption_chars": longest,
            "examples_per_subset": list(folders.values()),
            "resolution_count": len(resolutions),
            "resolutions": [{"width":w, "height":h, "files":n}
                            for (w,h),n in resolutions.most_common(50)],
            "buckets": [{"width": w, "height": h, "examples": n}
                        for (w, h), n in sorted(buckets.items())]}

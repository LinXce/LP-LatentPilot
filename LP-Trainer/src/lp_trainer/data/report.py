"""Privacy-preserving dataset statistics, computed from a single validated scan."""

from collections import Counter


def summarize(samples):
    buckets, folders = Counter(), Counter()
    texts, images = set(), set()
    flips = masks = longest = 0
    for item in samples:
        buckets[tuple(item["bucket"])] += item["repeats"]
        folders[item["directory"]] += item["repeats"]
        texts.add(item["prompt"])
        images.add(item["image_hash"])
        flips += item["flip"]
        masks += item["alpha_mask"]
        longest = max(longest, len(item["prompt"]))
    files = len(samples) - flips
    return {"image_files": files, "unique_images": len(images),
            "duplicate_files": files - len(images), "flipped_items": flips, "masked_items": masks,
            "unique_captions": len(texts), "longest_caption_chars": longest,
            "examples_per_subset": list(folders.values()),
            "buckets": [{"width": w, "height": h, "examples": n}
                        for (w, h), n in sorted(buckets.items())]}

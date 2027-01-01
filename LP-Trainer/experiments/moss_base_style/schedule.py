"""Paired MOSS time schedules. Pure planning, no CUDA and no model loads."""
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import random

CUTS = (200, 400, 600, 750, 900, 950, 1000)


def band(t):
    if type(t) is not int or not 1 <= t <= 1000:
        raise ValueError("MOSS 时间步应在 1～1000 之间")
    return bisect_left(CUTS, t)


def state_id(rng):
    return hashlib.sha256(rng.get_state().numpy().tobytes()).hexdigest()


def redistribute(order, times, size, seed):
    """Color epoch -> band-chunk edges by image. Each epoch sees each color once.

    Chunks have size N (except the last in each band). Completing the graph
    with virtual epochs makes it N-regular. Each matching removes one color.
    Thus each complete chunk visits all images, a partial chunk visits distinct
    images. This holds at every epoch boundary, including a truncated run.
    """
    if size < 1 or not order or len(order) != len(times) or len(order) % size:
        raise ValueError("需完整轮次且图序与时间步一一对应")
    epochs = len(order) // size
    if epochs > 400:
        raise ValueError("此独立实验一次最多规划 400 轮")
    images = sorted(set(order))
    if len(images) != size:
        raise ValueError("图片数量不一致")
    slots = []
    for start in range(0, len(order), size):
        group = order[start:start + size]
        if sorted(group) != images:
            raise ValueError("每轮每张训练图片须恰好出现一次")
        slots.append({image: start + i for i, image in enumerate(group)})

    rng = random.Random(seed)
    by_band = [[] for _ in CUTS]
    for pos, t in enumerate(times):
        by_band[band(t)].append(pos)
    chunks = [items[j:j + size] for items in by_band for j in range(0, len(items), size)]
    n = len(chunks)
    graph = [defaultdict(list) for _ in range(n)]
    pads = [epoch for epoch in range(epochs, n) for _ in range(size)]
    rng.shuffle(pads)
    for column, chunk in enumerate(chunks):
        for step in chunk:
            graph[step // size][column].append(step)
        for _ in range(size - len(chunk)):
            graph[pads.pop()][column].append(None)

    source = [-1] * len(order)

    def augment(epoch, seen):
        adjacent = list(graph[epoch])
        rng.shuffle(adjacent)
        adjacent.sort(key=lambda col: owner[col] is not None)
        for col in adjacent:
            if col in seen:
                continue
            seen.add(col)
            if owner[col] is None or augment(owner[col], seen):
                owner[col] = epoch
                return True
        return False

    rng.shuffle(images)
    for image in images:
        owner = [None] * n
        for epoch in rng.sample(range(n), n):
            if not augment(epoch, set()):
                raise RuntimeError("分段匹配失败")
        for column, epoch in enumerate(owner):
            edges = graph[epoch][column]
            pos = edges.pop(rng.randrange(len(edges)))
            if not edges:
                del graph[epoch][column]
            if epoch < epochs:
                source[slots[epoch][image]] = pos
    if sorted(source) != list(range(len(order))):
        raise RuntimeError("分配结果丢失或重复了时间步")
    return source


def short_slots(order, times, seed):
    """Split each image's exposures evenly, also within each sigma band."""
    rng = random.Random(seed)
    per_image = defaultdict(lambda: defaultdict(list))
    for step, (image, t) in enumerate(zip(order, times, strict=True)):
        per_image[image][band(t)].append(step)
    short = set()
    for groups in per_image.values():
        pending = []
        for visits in groups.values():
            rng.shuffle(visits)
            short.update(visits[:len(visits)//2])
            if len(visits) % 2:
                pending.append(visits[-1])
        rng.shuffle(pending)
        short.update(pending[:len(pending)//2])
    return short


def audit(rows, size):
    """Reject any changed timestep histogram and measure per-image coverage."""
    if not rows or size < 1 or len(rows) % size:
        raise ValueError("排程不是完整轮次")
    images = sorted({r["image"] for r in rows})
    if len(images) != size:
        raise ValueError("排程中的图数不匹配")
    counts = {key: [Counter() for _ in CUTS] for key in ("a", "b")}
    max_gap = 0
    for start in range(0, len(rows), size):
        epoch = rows[start:start + size]
        if (sorted(r["image"] for r in epoch) != images or
                sorted(r["source"] for r in epoch) != list(range(start + 1, start + size + 1)) or
                any(r["b"] != rows[r["source"] - 1]["a"] for r in epoch)):
            raise ValueError("存在跨轮调换、重复图或时间步不匹配")
        for row in epoch:
            for key in counts:
                counts[key][band(row[key])][row["image"]] += 1
        for dist in counts["b"]:
            values = [dist[i] for i in images]
            max_gap = max(max_gap, max(values) - min(values))
    if max_gap > 1:
        raise ValueError("时间段累计曝光次数差超过 1")
    def span(c):
        v = [c[i] for i in images]
        return {"min": min(v), "max": max(v), "unseen": v.count(0)}
    bands = [{"upper": cut, "total": sum(counts["a"][j].values()),
              **{k: span(v[j]) for k, v in counts.items()}} for j, cut in enumerate(CUTS)]
    return {"images": size, "steps": len(rows), "epochs": len(rows)//size,
            "max_prefix_gap": max_gap, "changed": sum(r["a"] != r["b"] for r in rows), "bands": bands}


def build(samples, settings, channels, stride, plan_seed):
    import torch
    from lp_trainer.objectives import timestep
    from lp_trainer.plan import epoch_batches

    generator = torch.Generator(device="cpu").manual_seed(settings["seed"])
    rows = []
    size = sum(not r.get("validation") for r in samples)
    for epoch in range(settings["max_epochs"]):
        batches = epoch_batches(samples, 1, settings["seed"], epoch, settings=settings)
        for i, in batches:
            w, h = samples[i]["bucket"]
            if samples[i].get("validation"):
                raise ValueError("留出图不能参与训练")
            t = timestep(generator, settings)
            # Mirror the native generator consumption, including bucket shape.
            torch.randn((1, channels, h // stride, w // stride), generator=generator, dtype=torch.float32)
            rows.append({"step": len(rows) + 1, "epoch": epoch + 1, "image": i + 1,
                         "a": t, "rng_after": state_id(generator)})
    order = [r["image"] for r in rows]
    times = [r["a"] for r in rows]
    source = redistribute(order, times, size, plan_seed)
    balanced = [times[i] for i in source]
    short_a = short_slots(order, times, plan_seed + 1)
    short_b = short_slots(order, balanced, plan_seed + 1)
    for i, row in enumerate(rows):
        row.update(source=source[i]+1, b=balanced[i], short_a=i in short_a, short_b=i in short_b)
    return rows, audit(rows, size)

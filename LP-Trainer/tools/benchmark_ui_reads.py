"""CPU diagnostics for the editor's read paths, using only temporary synthetic data."""

import inspect
import json
import platform
import sqlite3
import tempfile
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter

from lp_service import measurements
from lp_service.dataset_gallery import Entry, Index
from lp_service.dataset_pairs import PairIndex
from lp_service.dataset_quality import Quality
from lp_service.library import Library
from lp_service.library_order import normalized, projection
from lp_service.resources import Roots
from lp_service.store import Store, dump
from lp_trainer import __version__


def measure(name, read, *, step=0, repeats=11):
    # Report the first lookup separately from subsequent pages in the same
    # gallery. Trace one further call so instrumentation cannot skew timings.
    durations = []
    for i in range(repeats + 1):
        start = perf_counter()
        result = read(i * step)
        durations.append(1000 * (perf_counter() - start))
        if not i:
            total = result["total"]
        assert total == result["total"] and (result.get("items") or result.get("runs"))
    tracemalloc.start()
    try:
        read(step)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(json.dumps(dict(case=name, total=total, repeats=repeats, first_ms=round(durations[0], 3),
                          median_ms=round(median(durations[1:]), 3), peak_kib=round(peak / 1024, 1))))


def queue(home, count, layers):
    store = Store(home)
    plan = dict(total_epochs=50, total_steps=2600, steps_per_epoch=52)
    point = dict(**plan, step=2193, epoch=43, images_per_sec=1.22, it_per_sec=1.22, loss=0.713, lr=0.0001)
    if layers:
        point["gradients"] = {"layers": [
            dict(module=f"blocks.{k}.attn.query", norm=k/1278, rms=k/7834, count=17000) for k in range(layers)
        ]}
    progress, activity = dump(point), dump(dict(event="progress", **point))
    with store.connection(True) as db:
        db.executemany(
            """INSERT INTO runs(id,request,digest,created,updated,name,target,device,base_model,adapter,
               status,seq,progress,plan,workflow,engine,start_step,activity)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            ((str(i), str(i), "test", i, i, f"MOSS {i % 21}", "train", "cpu", "moss_image_base", "lora",
              "succeeded", 2193, progress, dump(plan), f"workflow.{i % 4}", "test", 0, activity)
             for i in range(count)),
        )
    if count > 1000:
        measure("sampling-history", lambda offset: store.page(sampling=True, offset=offset))
        return
    # The previous release performed the compact response step in the route.
    options = {"compact": True} if "compact" in inspect.signature(store.page).parameters else {}

    def read(offset):
        page = store.page(limit=30, offset=offset, managed=True, **options)
        if not options:
            for item in page["runs"]:
                for key in ("progress", "activity"):
                    measurements.compact(item[key])
        return page

    result = read(0)["runs"]
    assert len(result) == 30 and result[0]["progress"].get("gradient_layers", 0) == layers
    measure(f"queue-{layers}-layers", read)


def gallery():
    states = ("paired", "missing", "conflict", "fixed")
    names = ("试图", "image", "red")
    data = tuple(Entry(f"group/{i:06d}/{names[i % 3]}.jpg", states[i % 4], None) for i in range(100000))
    index = Index("left", data, 0, Quality("text"))
    measure("gallery", lambda off: index.page("left", off), step=48, repeats=9)
    measure("gallery-filter", lambda off: index.page("left", off, "IMAGE"), step=48, repeats=9)
    other = Index("right", data[::2], 0, Quality("text"))
    pairs = PairIndex(index, other)
    measure("paired-filter", lambda off: pairs.page(index, other, ["left", "right"], off, "1"),
            step=12, repeats=9)


def prompt_row(i):
    prompt = ("blue" if i % 5 == 0 else "red") + " flowers, backlight, 新鲜的花，蓝色天光。" * 4 + str(i)
    params = {"sample.prompts": [dict(prompt=prompt, width=1024, height=768)] * 2,
              "sample.negative_prompt": "ＷＡＴＥＲＭＡＲＫ"}
    name, info = f"写实 {i}", {"node_kind": "prompts"}
    key, terms = projection(name, info)
    return (f"{i:032x}", "preset", name, normalized(name), 1, i//2, dump(info),
            dump({"nodes": [{"params": params}]}), i % 7 or None, key, terms, 1)


def prompts(home):
    store = Store(home)
    library = Library(store, Roots(home))
    with store.connection(True) as db:
        db.executemany(
            """INSERT INTO library(id,kind,name,normalized,revision,updated,info,payload,accessed,
               name_key,search_terms,index_revision) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (prompt_row(i) for i in range(2000)),
        )
    for label, words, focus in (("name", "写实", ""), ("payload", "写实 blue 新鲜", ""),
                                ("locate", "写实 blue 新鲜", f"{1370:032x}")):
        def read(offset, q=words, selected=focus):
            return library.listing(kind="preset", q=q, node_kind="prompts", offset=offset,
                                   focus=selected, sort="name")

        measure("prompt-" + label, read, repeats=7)


def main():
    print(json.dumps(dict(engine=__version__, python=platform.python_version(), sqlite=sqlite3.sqlite_version)))
    for count, layers in [(64, 0), (64, 42), (64, 256), (15000, 0)]:
        with tempfile.TemporaryDirectory(prefix="lp-queue-") as tmp:
            queue(Path(tmp).resolve(), count, layers)
    gallery()
    with tempfile.TemporaryDirectory(prefix="lp-prompts-") as tmp:
        prompts(Path(tmp).resolve())


if __name__ == "__main__":
    main()

"""Maintainer-only helper. Resolve the three tested locks to Windows wheel URLs and hashes."""

import argparse
import concurrent.futures
import html.parser
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

from provision.inventory import platform_check  # noqa: E402

from lp_trainer.pins import pins  # noqa: E402

RANK = {tag: i for i, tag in enumerate(sys_tags())}


class TorchIndex(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = {}

    def handle_starttag(self, tag, attrs):
        if tag != "a" or not (href := dict(attrs).get("href")):
            return
        url, fragment = urllib.parse.urldefrag(href)
        name = urllib.parse.unquote(url.split("/")[-1])
        if name.endswith("-cp312-cp312-win_amd64.whl") and fragment.startswith("sha256="):
            self.links[name] = (url, fragment[7:])


def resolve(item):
    key, version = item
    if key == "torch":
        index = TorchIndex()
        with urllib.request.urlopen("https://download.pytorch.org/whl/cu130/torch/", timeout=45) as page:
            index.feed(page.read().decode())
        name = f"torch-{version}-cp312-cp312-win_amd64.whl"
        url, digest = index.links[name]
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
            size = int(response.headers["Content-Length"])
    else:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{key}/{version}/json", timeout=40) as page:
            files = json.load(page)["urls"]
        matches = []
        for file in files:
            if file["packagetype"] != "bdist_wheel" or file["yanked"]:
                continue
            package, actual, _, tags = parse_wheel_filename(file["filename"])
            if package == key and str(actual) == version and (compatible := tags & RANK.keys()):
                matches.append((min(RANK[t] for t in compatible), file["filename"], file))
        if not matches:
            raise ValueError(f"Missing CPython 3.12 Windows x64 wheel for {key}=={version}")
        _, name, file = min(matches)
        url, digest, size = file["url"], file["digests"]["sha256"], file["size"]
    return {"version": version, "name": name, "url": url, "sha256": digest, "bytes": size}


def main():
    platform_check()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "tools/provision/windows-wheels.json")
    dest = parser.parse_args().output
    result = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        pending = {pool.submit(resolve, pair): pair[0] for pair in pins(ROOT / "LP-Trainer").items()}
        for future in concurrent.futures.as_completed(pending):
            key = pending[future]
            try:
                result[key] = future.result()
            except Exception as exc:
                print(f"{key} failed: {exc}", flush=True)
    if set(result) != set(pins(ROOT / "LP-Trainer")):
        raise SystemExit("Incomplete lock. Existing wheel list has not been changed.")
    dest.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{dest}  {len(result)} wheels  {sum(v['bytes'] for v in result.values()):,} bytes")


if __name__ == "__main__":
    main()

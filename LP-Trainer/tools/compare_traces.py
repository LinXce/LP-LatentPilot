"""Compare a continuous validation trace with one or more consecutive run segments."""

import argparse
import json
import math
import re
import sys
from itertools import zip_longest
from pathlib import Path

from lp_trainer.files import UserError, plain_path

HASHES = ("parameters", "optimizer", "rng_in", "rng_out")
SCALARS = ("loss", "lr", "grad_norm")


def rows(paths):
    previous = None
    for file in paths:
        count = 0
        with plain_path(file).open(encoding="utf8") as lines:
            for count, line in enumerate(lines, 1):
                row = json.loads(line)
                if (not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] <= 0
                        or not all(isinstance(row.get(k), str) and re.fullmatch("[a-f0-9]{64}", row[k])
                                   for k in HASHES)
                        or not all(type(row.get(k)) in (int, float) and math.isfinite(row[k]) for k in SCALARS)
                        or not isinstance(row.get("batches"), list) or not row["batches"]
                        or not all(isinstance(group, list) and group
                                   and all(type(i) is int and i >= 0 for i in group) for group in row["batches"])):
                    raise UserError(f"更新记录无效 {file} 第 {count} 行")
                if previous is not None and row["step"] != previous + 1:
                    raise UserError(f"更新步不连续 {file} 第 {count} 行")
                previous = row["step"]
                yield row
        if not count:
            raise UserError(f"空验证记录 {file}")


def compare(baseline, segments):
    if not segments or any(baseline.samefile(file) for file in segments):
        raise UserError("请提供独立的基准和对照记录")
    total = changed = 0
    first = None
    for a, b in zip_longest(rows([baseline]), rows(segments)):
        total += 1
        if a == b:
            continue
        changed += 1
        if first is None:
            fields = (["missing"] if a is None or b is None else
                      sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]))
            first = {"step": (a or b)["step"], "fields": fields}
    return {"updates": total, "changed": changed, "first_difference": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("segments", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        report = compare(args.baseline, args.segments)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    print(json.dumps(report, ensure_ascii=False))
    sys.exit(int(bool(report["changed"])))

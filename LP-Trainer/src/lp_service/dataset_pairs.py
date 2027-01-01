"""Compact matching index for the two already sorted, read-only gallery listings."""

from array import array
from heapq import merge
from itertools import groupby
from operator import itemgetter


def _side(index, side):
    for i, entry in enumerate(index.entries):
        yield entry.name.rsplit(".", 1)[0].casefold(), side, i, entry.state == "conflict"


class PairIndex:
    """Two signed offsets per stem. Keep no second copy of directory names."""

    def __init__(self, negative, positive):
        self.rows = array("i")
        self.missing = self.conflicts = 0
        sides = merge(_side(negative, 0), _side(positive, 1))
        for _, group in groupby(sides, key=itemgetter(0)):
            row = [-1, -1]
            duplicate = False
            for _, side, index, conflict in group:
                row[side] = index
                duplicate |= conflict
            self.rows.extend(row)
            self.conflicts += duplicate
            self.missing += -1 in row and not duplicate

    @property
    def pairs(self):
        return len(self.rows) // 2 - self.missing - self.conflicts

    def page(self, negative, positive, keys, offset=0, q="", issues=False):
        count = len(self.rows) // 2
        query = q.strip().casefold()
        filtered = issues or bool(query)
        matches, items = 0, []
        # The common, unfiltered page touches only the requested entries.
        indices = range(count) if filtered else range(offset, min(count, offset + 12))
        for i in indices:
            a, b = self.rows[2*i], self.rows[2*i+1]
            left = negative.entries[a] if a >= 0 else None
            right = positive.entries[b] if b >= 0 else None
            duplicate = any(entry and entry.state == "conflict" for entry in (left, right))
            if issues and left and right and not duplicate:
                continue
            name = (left or right).name.rsplit(".", 1)[0]
            if query and query not in name.casefold():
                continue
            if not filtered or offset <= matches < offset + 12:
                items.append({"name": name, "sides": [a if left else None, b if right else None],
                              "conflict": duplicate})
            matches += 1
        return dict(keys=keys, items=items, offset=offset, total=matches if filtered else count,
                    pairs=self.pairs, missing=self.missing, conflicts=self.conflicts,
                    skipped=negative.skipped+positive.skipped)

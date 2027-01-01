"""Compact matching index for the two already sorted, read-only gallery listings."""

from array import array
from heapq import merge
from itertools import groupby
from operator import itemgetter

_PAGE = 12


def _side(index, side):
    for i, entry in enumerate(index.entries):
        yield entry.name.rsplit(".", 1)[0].casefold(), side, i, entry.state == "conflict"


class PairIndex:
    """Two signed offsets per stem. Keep no second copy of directory names."""

    def __init__(self, negative, positive):
        self.rows = array("i")
        self._filtered = None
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

    def _selection(self, negative, positive, q, issues):
        count = len(self.rows) // 2
        query = q.strip().casefold()
        if not issues and not query:
            return range(count)
        saved = self._filtered
        if saved and saved[:2] == (query, issues):
            return saved[2]
        indices = array("I")
        for i in range(count):
            a, b = self.rows[2*i], self.rows[2*i+1]
            if issues and a >= 0 and b >= 0 and not self._duplicate(negative, positive, a, b):
                continue
            if query and query not in _stem(negative, positive, a, b).casefold():
                continue
            indices.append(i)
        # At most one row offset per stem. Publish only the completed result.
        self._filtered = (query, issues, indices)
        return indices

    @staticmethod
    def _duplicate(negative, positive, a, b):
        return (a >= 0 and negative.entries[a].state == "conflict"
                or b >= 0 and positive.entries[b].state == "conflict")

    def page(self, negative, positive, keys, offset=0, q="", issues=False):
        indices = self._selection(negative, positive, q, issues)
        items = []
        for i in indices[offset:offset + _PAGE]:
            a, b = self.rows[2*i], self.rows[2*i+1]
            items.append({"name": _stem(negative, positive, a, b),
                          "sides": [a if a >= 0 else None, b if b >= 0 else None],
                          "conflict": self._duplicate(negative, positive, a, b)})
        return dict(keys=keys, items=items, offset=offset, total=len(indices),
                    pairs=self.pairs, missing=self.missing, conflicts=self.conflicts,
                    skipped=negative.skipped+positive.skipped)


def _stem(negative, positive, a, b):
    entry = negative.entries[a] if a >= 0 else positive.entries[b]
    return entry.name.rsplit(".", 1)[0]

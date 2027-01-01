"""Small, session-local page selections for a read-only gallery."""

from array import array
from collections import Counter
from dataclasses import dataclass

from .dataset_quality import FILTERS
from .errors import require

_STATES = ("all", "paired", "missing", "conflict", "fixed")


@dataclass(frozen=True, slots=True)
class Selection:
    checked: bool
    query: str
    state: str
    counts: dict[str, int]
    indices: range | array


def _select(entries, quality, checked, query, state):
    counts = dict.fromkeys(_STATES + FILTERS if checked else _STATES, 0)
    require(state in counts, "不支持的图片筛选条件")
    if not checked and not query and state == "all":
        counts.update(Counter(entry.state for entry in entries))
        counts["all"] = len(entries)
        return Selection(False, "", state, counts, range(len(entries)))

    indices = None if state == "all" and not query else array("I")
    for i, entry in enumerate(entries):
        if query and query not in entry.name.casefold():
            continue
        issues = quality.issues(i, entry.state) if checked else ()
        if indices is not None and (state == "all" or state == entry.state or state in issues):
            indices.append(i)
        counts["all"] += 1
        counts[entry.state] += 1
        for issue in issues:
            counts[issue] += 1
    return Selection(checked, query, state, counts, range(len(entries)) if indices is None else indices)


class GalleryPages:
    """Keep base counts and at most one compact array of filtered offsets.

    Index entries never change. Analysis becomes visible in one step when
    complete. Concurrent readers only exchange finished selections, never a
    partially filled buffer or a response object that a caller can mutate.
    """

    def __init__(self):
        self._base = self._filtered = None

    def select(self, entries, quality, q, state):
        query = q.strip().casefold()
        checked = quality.done
        base = not query and state == "all"
        saved = self._base if base else self._filtered
        if saved and saved.checked == checked and saved.query == query and saved.state == state:
            return saved
        result = _select(entries, quality, checked, query, state)
        if base:
            self._base = result
        else:
            self._filtered = result
        return result

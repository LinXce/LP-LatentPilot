"""Paging must never change item IDs, leak responses, or reread the full session."""

import unittest
from concurrent.futures import ThreadPoolExecutor

try:
    from lp_service.dataset_gallery import Entry, Index
    from lp_service.dataset_pairs import PairIndex
    from lp_service.dataset_quality import Quality
    from lp_service.errors import Problem
except ImportError:
    raise unittest.SkipTest("gallery paging requires service dependencies") from None


class ObservedEntries(tuple):
    scans = 0
    reads = 0

    def __iter__(self):
        self.scans += 1
        return super().__iter__()

    def __getitem__(self, i):
        self.reads += 1
        return super().__getitem__(i)


def _gallery(count=400):
    entries = ObservedEntries(
        Entry(f"照片/{i:04d}-Étoile.jpg", "missing" if i % 3 == 0 else "paired", None)
        for i in range(count)
    )
    return Index("data", entries, 2, Quality("text"))


class DatasetPageTests(unittest.TestCase):
    def test_common_page_and_last_query_only_read_requested_ids(self):
        index = _gallery()
        first = index.page("A")
        first["counts"]["all"] = 7
        filtered = index.page("A", q=" ÉTOILE ", state="missing")
        filtered["items"][0]["id"] = 23
        scans = index.entries.scans
        index.entries.reads = 0
        later = index.page("B", 48, q="étoile", state="missing")
        self.assertEqual(later["key"], "B")
        self.assertEqual([item["id"] for item in later["items"]], list(range(144, 288, 3)))
        self.assertEqual(index.entries.reads, 48)
        self.assertEqual(index.page("A", q="étoile", state="missing")["items"][0]["id"], 0)
        self.assertEqual(index.page("A", 399)["counts"]["all"], 400)
        self.assertEqual(index.page("A", 10**30)["items"], [])
        self.assertEqual(index.entries.scans, scans)
        self.assertEqual(index.page("A", q="unknown")["total"], 0)
        self.assertEqual(index.page("A", state="paired")["total"], 266)
        self.assertEqual(_gallery(0).page("A")["total"], 0)
        with self.assertRaises(Problem):
            index.page("A", state="unknown")

    def test_completed_check_invalidates_both_views(self):
        index = _gallery(30)
        index.page("x")
        index.page("x", q="Étoile")
        index.quality.flags = bytearray([1] * 30)
        with self.assertRaises(Problem):
            index.page("x", state="review")
        self.assertNotIn("quality", index.page("x"))
        index.quality.done = True
        for query in ("", "Étoile"):
            view = index.page("x", q=query)
            self.assertEqual(view["counts"]["review"], 30)
            self.assertIn("unreadable", view["items"][0]["issues"])
            self.assertEqual(index.page("x", 7, query, "unreadable")["items"], view["items"][7:])

    def test_concurrent_pages_keep_independent_selections(self):
        index = _gallery(1200)

        def read(k):
            state = ("missing", "paired", "all")[k % 3]
            q = str(k % 7)
            expected = [i for i, entry in enumerate(index.entries)
                        if q in entry.name and state in ("all", entry.state)]
            page = index.page("x", k, q, state)
            self.assertEqual(page["total"], len(expected))
            self.assertEqual([r["id"] for r in page["items"]], expected[k:k + 48])

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(read, range(50)))

    def test_filtered_pairs_keep_original_offsets_and_skip_second_scan(self):
        left = _gallery()
        right = Index("other", ObservedEntries(left.entries[::2]), 3, Quality("fixed"))
        pairs = PairIndex(left, right)

        def select(offset, issues):
            return pairs.page(left, right, ["a", "b"], offset, q=" ÉTOILE ", issues=issues)

        self.assertEqual(select(0, True)["total"], 200)
        left.entries.reads = right.entries.reads = 0
        page = select(12, True)
        self.assertLessEqual(left.entries.reads + right.entries.reads, 36)
        self.assertEqual([row["sides"] for row in page["items"]], [[i, None] for i in range(25, 49, 2)])
        self.assertEqual(select(12, False)["items"][0]["sides"], [12, 6])
        self.assertEqual(select(200, True)["items"], [])
        self.assertEqual(pairs.page(left, right, ["a", "b"])["skipped"], 5)

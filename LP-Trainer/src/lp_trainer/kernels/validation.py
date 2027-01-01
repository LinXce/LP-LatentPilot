"""Once per run and shape, compare candidate output before accepting its implementation."""
from collections import Counter


class Dispatch:
    """Bound decision state in the presence of variable token lengths."""

    def __init__(self, limit=128):
        self.limit = limit
        self.seen = {}
        self.counts = Counter()

    def accept(self, signature, probe):
        reason = self.seen.get(signature)
        if reason is None:
            if len(self.seen) >= self.limit:
                self.counts["limit"] += 1
                return False
            # Compilation / library incompatibilities are handled by the caller.
            # Do not mask failures from executing a potentially broken kernel.
            reason = "used" if probe() else "mismatch"
            self.seen[signature] = reason
        self.counts[reason] += 1
        return reason == "used"

    def skip(self, reason):
        self.counts[reason] += 1

    def summary(self):
        return {"signatures": len(self.seen), "calls": sum(self.counts.values()),
                "used": self.counts["used"],
                "fallbacks": {k: n for k, n in self.counts.items() if k != "used"}}

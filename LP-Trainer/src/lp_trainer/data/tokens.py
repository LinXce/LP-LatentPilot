"""Token limits validate complete prompts. They never truncate or pad text."""


def valid_token_count(count: int, limit: int) -> bool:
    return count > 0 and (limit == 0 or count <= limit)


def token_limit_key(limit: int) -> int:
    # Older v2 caches and checkpoints include the former default in their
    # fingerprints. Keep those keys for the new default only. Length is
    # always checked against the actual configuration, including on cache hits.
    return limit or 4096

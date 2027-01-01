"""Emit the offline UI contract. No models or private locations are included."""

import argparse
import json
from pathlib import Path

from lp_service.catalog import snapshot

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    contract = snapshot()
    data = json.dumps(contract, ensure_ascii=False, separators=(",", ":")) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(data, encoding="utf8", newline="\n")
    print("Catalog", len(contract["catalogs"]), "combinations")

"""Isolated launcher for a checkout bound by a desktop manager.

Run with an engine-owned interpreter and -I. Some portable interpreters use
a ._pth file, so neither the working directory nor PYTHONPATH can select the
correct engine version reliably.
"""

import sys
from pathlib import Path


def start():
    source = Path(__file__).resolve().parent / "src"
    if not (source / "lp_trainer" / "__init__.py").is_file():
        raise SystemExit("Incomplete LP-Trainer source directory")
    sys.path.insert(0, str(source))
    from lp_trainer.cli import main

    return main()


if __name__ == "__main__":
    sys.exit(start())

"""Write the model zoo catalog as JSON for the static web demo (GitHub Pages).

Usage: python scripts/export_zoo.py apps/web/zoo.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from quant_os_core.zoo import CATALOG, summary


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: export_zoo.py OUTPUT.json", file=sys.stderr)
        return 2
    payload = {**summary(), "entries": [entry.to_dict() for entry in CATALOG]}
    Path(argv[1]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

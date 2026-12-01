"""Write the strategy-lab result grid as JSON for the static web demo (GitHub Pages).

Usage: python scripts/export_lab.py apps/web/lab.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from quant_os_core.lab import lab_grid


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: export_lab.py OUTPUT.json", file=sys.stderr)
        return 2
    Path(argv[1]).write_text(json.dumps(lab_grid(), separators=(",", ":")) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

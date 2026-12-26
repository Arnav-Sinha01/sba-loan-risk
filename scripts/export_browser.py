"""Write docs/model.json (the chosen model as weights) and docs/results.json (its test results) for the demo page.

python scripts/export_browser.py --model path/to/models.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from sba_risk.browser import export

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="models.pkl written by scripts/train.py")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "model.json")
    args = ap.parse_args()
    with args.model.open("rb") as fh:
        bundle = pickle.load(fh)  # our own file, written by scripts/train.py
    args.out.write_text(json.dumps(export(bundle), separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")
    final = json.loads((ROOT / "results" / "final.json").read_text(encoding="utf-8"))
    results = {
        "test": final["test"]["logistic"],
        "test_lightgbm": final["test"]["lightgbm"],
        "covid": final["covid"]["logistic"],
    }
    (args.out.parent / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

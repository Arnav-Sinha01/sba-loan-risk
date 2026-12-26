"""Score a CSV of applications from the command line.

    python -m sba_risk.cli --model F:/mission-ml/runs/sba/models.pkl examples/applications.csv

The CSV may use the API field names (approval_date, gross_approval, ...) or the SBA FOIA column names.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .score import Scorer


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--use", choices=["logistic", "lightgbm"], help="default: the model chosen on validation")
    ap.add_argument("--jsonl", action="store_true", help="one JSON object per line instead of a table")
    args = ap.parse_args(argv)

    scorer = Scorer.load(args.model, args.use)
    apps = pd.read_csv(args.csv, dtype={"naics_code": str, "NaicsCode": str, "franchise_code": str, "FranchiseCode": str})
    results = scorer.score(apps)
    if args.jsonl:
        for r in results:
            sys.stdout.write(json.dumps(r) + "\n")
        return
    for i, r in enumerate(results):
        why = "; ".join(x["label"] for x in r["reasons"]) or "-"
        print(f"{i:>3}  {r['probability']:7.2%}  decile {r['risk_decile']:>2}  {r['times_average']:4.1f}x average  {why}")


if __name__ == "__main__":
    main()

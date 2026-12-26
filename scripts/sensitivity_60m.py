"""Does the 36-month model also find the loans that fail later? Scores FY2018 loans against both windows.

    python scripts/build_features.py --loans F:/mission-ml/data/sba/loans_7a.parquet --months 60 --check-only \
        --out F:/mission-ml/data/sba/features_60m_check.parquet
    python scripts/build_features.py --loans F:/mission-ml/data/sba/loans_7a.parquet --months 36 --check-only \
        --out F:/mission-ml/data/sba/features_36m_check.parquet
    python scripts/sensitivity_60m.py --models F:/mission-ml/runs/sba/models.pkl \
        --tables F:/mission-ml/data/sba/features_36m_check.parquet F:/mission-ml/data/sba/features_60m_check.parquet

No model is trained or chosen here, and the test years are not read: every loan scored is from FY2018 (FY2017 tuned LightGBM, so it is left out).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sba_risk.features import FEATURES  # noqa: E402
from sba_risk.metrics import scores  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--tables", type=Path, nargs=2, required=True, metavar=("TABLE_36M", "TABLE_60M"))
    ap.add_argument("--out", type=Path, default=Path("results/sensitivity_60m.json"))
    args = ap.parse_args()
    saved = pickle.loads(args.models.read_bytes())  # our own file, written by train.py
    report = {}
    for months, table in zip((36, 60), args.tables, strict=True):
        df = pd.read_parquet(table, columns=[*FEATURES, "charged_off", "approval_fy"], filters=[("approval_fy", "==", 2018)])
        report[f"{months}_months"] = {
            name: scores(df.charged_off.to_numpy(), m.predict(df), saved["train_rate"]) for name, m in saved["models"].items()
        }
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for window, by_model in report.items():
        for name, s in by_model.items():
            print(window, name, {k: round(s[k], 4) for k in ("loans", "rate", "pr_auc", "roc_auc", "top_decile_capture")})


if __name__ == "__main__":
    main()

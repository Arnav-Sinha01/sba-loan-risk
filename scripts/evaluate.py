"""Score the frozen models once on the years nothing was tuned on: 2019-2021 (COVID) and 2022-2023 (test).

    python scripts/evaluate.py --features F:/mission-ml/data/sba/features_36m.parquet --models F:/mission-ml/runs/sba/models.pkl

Refuses to overwrite an earlier result, so a second look at the test years has to be a deliberate act.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sba_risk.features import FEATURES  # noqa: E402
from sba_risk.metrics import paired_bootstrap, scores  # noqa: E402


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Predicted against actual charge-off rate in ten equal groups, from the safest loans to the riskiest."""
    order = np.argsort(p, kind="stable")
    return [
        {"loans": len(i), "predicted": float(p[i].mean()), "actual": float(y[i].mean())} for i in np.array_split(order, bins)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/final.json"))
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(
            f"{args.out} already exists: the test years have been scored. Delete it only if you will say so in the README."
        )

    raw = args.models.read_bytes()
    saved = pickle.loads(raw)  # our own file, written by train.py
    df = pd.read_parquet(
        args.features,
        columns=[*FEATURES, "charged_off", "split", "approval_date"],
        filters=[("split", "in", ["covid", "test"])],
    )
    report = {
        "models_sha256": hashlib.sha256(raw).hexdigest(),
        "chosen_on_validation": saved["chosen"],
        "train_rate": saved["train_rate"],
    }
    for split, part in df.groupby("split"):
        y = part.charged_off.to_numpy()
        p = {k: m.predict(part) for k, m in saved["models"].items()}
        months = pd.to_datetime(part.approval_date).dt.strftime("%Y-%m").to_numpy()
        report[split] = {
            **{k: scores(y, v, saved["train_rate"]) | {"calibration": calibration_table(y, v)} for k, v in p.items()},
            "lightgbm_minus_logistic_pr_auc": paired_bootstrap(y, p["logistic"], p["lightgbm"], months),
        }
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    show = ("rate", "pr_auc", "roc_auc", "top_decile_capture", "brier_skill", "predicted_to_actual")
    for split in ("covid", "test"):
        for k in saved["models"]:
            print(split, k, {m: round(report[split][k][m], 4) for m in show})
        print(split, "lightgbm - logistic", report[split]["lightgbm_minus_logistic_pr_auc"])


if __name__ == "__main__":
    main()

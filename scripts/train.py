"""Train both models on 2010-2016 and choose between them on 2017-2018. Never reads the COVID or test years.

    python scripts/train.py --features F:/mission-ml/data/sba/features_36m.parquet --out F:/mission-ml/runs/sba

FY2017 picks the LightGBM settings and number of trees. FY2018, which neither model has used, compares the two and
fits the calibration. LightGBM is kept only if its PR-AUC gain over logistic regression is clearly above zero.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sba_risk.features import CATEGORICAL, FEATURES, NUMERIC  # noqa: E402
from sba_risk.metrics import paired_bootstrap, scores  # noqa: E402
from sba_risk.model import calibrate, fit_boosted, fit_logistic  # noqa: E402

GRID = [(leaves, child) for leaves in (15, 31, 63) for child in (200, 1000)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rates", type=Path, help="monthly_rates.parquet from build_features.py (default: next to --features)")
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cols = [*FEATURES, "charged_off", "approval_fy", "approval_date"]
    df = pd.read_parquet(args.features, columns=cols, filters=[("split", "in", ["train", "validation"])])
    train, tune, check = df[df.approval_fy <= 2016], df[df.approval_fy == 2017], df[df.approval_fy == 2018]
    base_rate = float(train.charged_off.mean())

    logistic = {}
    for c in (0.01, 0.1, 1.0):
        m = fit_logistic(train, c)
        logistic[c] = (average_precision_score(tune.charged_off, m.predict_proba(tune[FEATURES])[:, 1]), m)
        print(f"logistic C={c}: PR-AUC {logistic[c][0]:.4f} on FY2017", flush=True)
    best_c = max(logistic, key=lambda c: logistic[c][0])

    boosted = {}
    for leaves, child in GRID:
        m = fit_boosted(train, tune, leaves, child)
        ap_tune = average_precision_score(tune.charged_off, m.predict_proba(tune)[:, 1])
        boosted[(leaves, child)] = (ap_tune, m)
        print(
            f"lightgbm leaves={leaves} min_child={child}: PR-AUC {ap_tune:.4f} on FY2017, {m.booster.best_iteration} trees",
            flush=True,
        )
    best_grid = max(boosted, key=lambda k: boosted[k][0])

    models = {"logistic": logistic[best_c][1], "lightgbm": boosted[best_grid][1]}
    raw = {k: m.predict_proba(check[FEATURES])[:, 1] for k, m in models.items()}
    weeks = pd.to_datetime(check.approval_date).dt.strftime("%G-%V").to_numpy()
    gain = paired_bootstrap(check.charged_off, raw["logistic"], raw["lightgbm"], weeks)
    # Same settings with business age blanked out: how much rests on a column whose wording changed during 2018?
    no_age = [d.assign(business_age="existing") for d in (train, tune, check)]
    ageless = fit_boosted(no_age[0], no_age[1], *best_grid).predict_proba(no_age[2])[:, 1]
    chosen = "lightgbm" if gain["low"] > 0 else "logistic"
    report = {
        "train_rate": base_rate,
        "settings": {
            "logistic_C": best_c,
            "lightgbm_leaves": best_grid[0],
            "lightgbm_min_child": best_grid[1],
            "lightgbm_trees": models["lightgbm"].booster.best_iteration,
        },
        "tuning_fy2017_pr_auc": {
            "logistic": {str(k): v[0] for k, v in logistic.items()},
            "lightgbm": {f"{k[0]}/{k[1]}": v[0] for k, v in boosted.items()},
        },
        "fy2018_uncalibrated": {k: scores(check.charged_off, p, base_rate) for k, p in raw.items()},
        "fy2018_lightgbm_minus_logistic_pr_auc": gain,
        "fy2018_lightgbm_without_business_age": scores(check.charged_off, ageless, base_rate),
        "chosen": chosen,
    }
    final = {k: calibrate(m, check) for k, m in models.items()}
    report["calibration"] = {k: {"slope": m.slope, "intercept": m.intercept} for k, m in final.items()}
    bundle = {
        "models": final,
        "train_rate": base_rate,
        "chosen": chosen,
        # For scoring new applications: the market rate table behind rate_gap, a typical loan to explain against,
        # and where FY2018 loans fall, so a score can be read as "riskier than 90% of 2018 approvals".
        "rates": pd.read_parquet(args.rates or args.features.with_name("monthly_rates.parquet")),
        "reference": {c: train[c].mode().iat[0] for c in CATEGORICAL} | {c: float(train[c].median()) for c in NUMERIC},
        "decile_cutoffs": np.quantile(final[chosen].predict(check), np.linspace(0.1, 0.9, 9)).tolist(),
    }
    with (args.out / "models.pkl").open("wb") as fh:
        pickle.dump(bundle, fh)
    args.results.mkdir(exist_ok=True)
    (args.results / "validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("settings", "fy2018_uncalibrated", "fy2018_lightgbm_minus_logistic_pr_auc", "chosen")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

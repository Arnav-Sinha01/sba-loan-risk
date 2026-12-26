"""Export the chosen logistic model as JSON, so `docs/scorer.js` can score applications in a browser with no server.

A logistic model is a sum: an intercept, a weight times each standardised number, and one weight per category. The
export is those weights, plus the calibration, the decile cutoffs, the typical-loan values used for reasons, and the
monthly rate table. The feature rules themselves are written out again in `docs/scorer.js`, and
tests/test_browser.py runs that file against `Scorer` to check that the two agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import CATEGORICAL, NUMERIC
from .score import LABELS

UNSEEN = "\x00unseen"  # a value no training loan had, to find the weight an unknown category gets


def key(value) -> str:
    """A category as a JSON key. A missing value becomes "null", which is what the page looks up for one."""
    return "null" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def export(bundle: dict) -> dict:
    if bundle["chosen"] != "logistic":
        raise ValueError("only the logistic model can be exported; LightGBM would need its trees in the page")
    calibrated = bundle["models"]["logistic"]
    pipeline = calibrated.model
    encode, regression = pipeline[0], pipeline[-1]
    weights = dict(zip(encode.get_feature_names_out(), regression.coef_[0], strict=True))

    imputer, scaler = encode.named_transformers_["num"]
    numeric = {
        f: {
            "median": float(imputer.statistics_[i]),
            "mean": float(scaler.mean_[i]),
            "scale": float(scaler.scale_[i]),
            "weight": float(weights[f"num__{f}"]),
        }
        for i, f in enumerate(NUMERIC)
    }

    onehot = encode.named_transformers_["cat"]
    names = onehot.get_feature_names_out()
    reference = bundle["reference"]
    categories, unknown = {}, {}
    for j, f in enumerate(CATEGORICAL):
        values = list(onehot.categories_[j]) + [UNSEEN]
        # Every other column at a typical value; only this feature's block of the one-hot output is read.
        probe = pd.DataFrame({c: [reference[c]] * len(values) for c in CATEGORICAL}).astype(object)
        probe[f] = values
        block = [i for i, n in enumerate(names) if n.startswith(f"{f}_")]
        out = onehot.transform(probe)
        rows = out.toarray() if hasattr(out, "toarray") else np.asarray(out)
        w = rows[:, block] @ np.array([weights[f"cat__{names[i]}"] for i in block])
        categories[f] = {key(v): float(x) for v, x in zip(values[:-1], w[:-1], strict=True)}
        unknown[f] = float(w[-1])

    rates = bundle["rates"].assign(month=lambda d: pd.to_datetime(d["month"]).dt.strftime("%Y-%m"))
    last_month = rates["month"].max()
    return {
        "model": "logistic",
        "intercept": float(regression.intercept_[0]),
        "numeric": numeric,
        "categories": categories,
        "unknown": unknown,
        "calibration": {"slope": calibrated.slope, "intercept": calibrated.intercept},
        "decile_cutoffs": [float(c) for c in bundle["decile_cutoffs"]],
        "train_rate": float(bundle["train_rate"]),
        "reference": {k: (float(v) if k in NUMERIC else str(v)) for k, v in reference.items()},
        "labels": LABELS,
        "last_month": last_month,
        "rates": {
            fv: dict(sorted(zip(g["month"], g["usual_rate"].astype(float), strict=True))) for fv, g in rates.groupby("fv")
        },
    }

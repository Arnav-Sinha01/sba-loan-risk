"""Score loan applications with the saved model: a calibrated probability, a risk decile and the main reasons.

The reasons come from swapping one input at a time for the value a typical training loan has, and seeing how much
the predicted risk falls. They explain the model to an underwriter; they are not the adverse-action reasons a
lender owes an applicant.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, application_features
from .model import logit

# API field -> SBA column. The same names the FOIA file uses, so a row from it can be scored as it is.
FIELDS = {
    "approval_date": "ApprovalDate",
    "gross_approval": "GrossApproval",
    "sba_guaranteed_approval": "SBAGuaranteedApproval",
    "initial_interest_rate": "InitialInterestRate",
    "fixed_or_variable": "FixedorVariableInterestInd",
    "jobs_supported": "JobsSupported",
    "revolver": "RevolverStatus",
    "collateral": "CollateralInd",
    "processing_method": "ProcessingMethod",
    "business_type": "BusinessType",
    "business_age": "BusinessAge",
    "naics_code": "NaicsCode",
    "project_state": "ProjectState",
    "franchise_code": "FranchiseCode",
}

NUMBERS = ["GrossApproval", "SBAGuaranteedApproval", "InitialInterestRate", "JobsSupported"]
TEXT = [c for c in FIELDS.values() if c not in NUMBERS and c != "ApprovalDate"]

LABELS = {
    "log_amount": "loan amount",
    "guarantee_share": "share guaranteed by the SBA",
    "rate_gap": "interest rate against similar loans the month before",
    "jobs": "jobs supported",
    "log_amount_per_job": "amount per job supported",
    "fixed_or_variable": "fixed or variable rate",
    "revolver": "revolving line of credit",
    "collateral": "collateral",
    "program": "SBA delivery program",
    "business_type": "business type",
    "business_age": "business age",
    "naics2": "industry sector",
    "naics3": "industry subsector",
    "state": "project state",
    "franchise": "franchise",
}


class Scorer:
    def __init__(self, bundle: dict, model: str | None = None) -> None:
        self.name = model or bundle["chosen"]
        self.model = bundle["models"][self.name]
        self.rates = bundle["rates"]
        self.reference = bundle["reference"]
        self.cutoffs = np.asarray(bundle["decile_cutoffs"])
        self.train_rate = bundle["train_rate"]

    @classmethod
    def load(cls, path: Path, model: str | None = None) -> Scorer:
        with Path(path).open("rb") as fh:
            return cls(pickle.load(fh), model)  # our own file, written by scripts/train.py

    def features(self, applications: pd.DataFrame) -> pd.DataFrame:
        """Applications with API field names or SBA column names -> model inputs (plus rate_month_missing)."""
        raw = applications.rename(columns=FIELDS)
        raw = raw.reindex(columns=list(FIELDS.values()))
        # Fixed types, so a field every application in a batch left out is still text to the SQL, not a number.
        raw[TEXT] = raw[TEXT].astype("string")
        raw[NUMBERS] = raw[NUMBERS].astype(float)
        raw["ApprovalDate"] = pd.to_datetime(raw["ApprovalDate"])
        return application_features(raw, self.rates)

    def score(self, applications: pd.DataFrame, reasons: int = 3) -> list[dict]:
        x = self.features(applications)
        p = self.model.predict(x)
        # One copy of every application per input, with that input set to a typical loan's value.
        swapped = pd.concat([x[FEATURES].assign(**{f: self.reference[f]}) for f in FEATURES], ignore_index=True)
        drop = logit(p)[None, :] - logit(self.model.predict(swapped)).reshape(len(FEATURES), len(x))
        out = []
        for j in range(len(x)):
            # Ties at 9 decimals (two inputs that always move together) go to the input listed first, so the page
            # and the service pick the same reasons.
            order = sorted(range(len(FEATURES)), key=lambda i: (-round(float(drop[i, j]), 9), i))
            top = [i for i in order[:reasons] if drop[i, j] > 0]
            out.append(
                {
                    "probability": float(p[j]),
                    "times_average": float(p[j] / self.train_rate),
                    "risk_decile": int(np.searchsorted(self.cutoffs, p[j], side="right")) + 1,
                    "reasons": [
                        {"feature": FEATURES[i], "label": LABELS[FEATURES[i]], "log_odds": round(float(drop[i, j]), 3)}
                        for i in top
                    ],
                    "warnings": ["no market rate for this month yet; used the latest known"]
                    if bool(x["rate_month_missing"].iat[j])
                    else [],
                }
            )
        return out

"""HTTP scoring service.

SBA_RISK_MODEL=F:/mission-ml/runs/sba/models.pkl uvicorn sba_risk.api:app --host 127.0.0.1 --port 8010
"""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field, model_validator

from .score import Scorer


class Application(BaseModel):
    """What a lender knows when the loan is approved. Field meanings follow the SBA 7(a) FOIA data dictionary."""

    approval_date: date
    gross_approval: float = Field(gt=0, description="Loan amount approved, USD")
    sba_guaranteed_approval: float = Field(ge=0, description="Part of the loan the SBA guarantees, USD")
    initial_interest_rate: float | None = Field(default=None, gt=0, lt=40, description="Percent")
    fixed_or_variable: Literal["F", "V"]
    jobs_supported: float = Field(default=0, ge=0)
    revolver: Literal["Y", "N"] = "N"
    collateral: Literal["Y", "N"] = "N"
    processing_method: str = Field(examples=["SBA Express Program", "Preferred Lenders Program", "7a General"])
    business_type: Literal["CORPORATION", "INDIVIDUAL", "PARTNERSHIP"] | None = None
    business_age: str | None = Field(
        default=None, examples=["Existing or more than 2 years old", "Startup, Loan Funds will Open Business"]
    )
    naics_code: str | None = Field(default=None, pattern=r"^\d{2,6}$")
    project_state: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    franchise_code: str | None = None

    @model_validator(mode="after")
    def guarantee_within_loan(self) -> Application:
        if self.sba_guaranteed_approval > self.gross_approval:
            raise ValueError("sba_guaranteed_approval cannot exceed gross_approval")
        return self


class Reason(BaseModel):
    feature: str
    label: str
    log_odds: float = Field(description="How much lower the log-odds would be with a typical loan's value")


class Score(BaseModel):
    probability: float = Field(description="Chance of charge-off within 36 months of first disbursement")
    times_average: float = Field(description="Probability divided by the 2010-2016 charge-off rate")
    risk_decile: int = Field(ge=1, le=10, description="10 = riskier than 90% of FY2018 approvals")
    reasons: list[Reason]
    warnings: list[str]


class ScoreResponse(BaseModel):
    model: str
    scores: list[Score]


@lru_cache(maxsize=1)
def get_scorer() -> Scorer:
    return Scorer.load(Path(os.environ.get("SBA_RISK_MODEL", "models.pkl")))


Model = Annotated[Scorer, Depends(get_scorer)]


app = FastAPI(title="SBA 7(a) loan risk", version="0.1.0")


@app.get("/health")
def health(scorer: Model) -> dict:
    return {"status": "ok", "model": scorer.name}


@app.post("/score", response_model=ScoreResponse)
def score(applications: list[Application], scorer: Model) -> ScoreResponse:
    df = pd.DataFrame([a.model_dump() for a in applications])
    return ScoreResponse(model=scorer.name, scores=scorer.score(df))

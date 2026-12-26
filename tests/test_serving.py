import pickle
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sba_risk import api, cli
from sba_risk.features import CATEGORICAL, FEATURES, NUMERIC, application_features, build, monthly_rates
from sba_risk.model import calibrate, fit_boosted, fit_logistic
from sba_risk.score import FIELDS, Scorer

APPLICATION = {
    "approval_date": "2014-06-12", "gross_approval": 150000.0, "sba_guaranteed_approval": 75000.0,
    "initial_interest_rate": 7.5, "fixed_or_variable": "V", "jobs_supported": 4, "revolver": "N", "collateral": "Y",
    "processing_method": "SBA Express Program", "business_type": "CORPORATION",
    "business_age": "Existing or more than 2 years old", "naics_code": "722511", "project_state": "TX",
}  # fmt: skip


def raw_loans(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount = rng.choice([50e3, 150e3, 500e3], n)
    return pd.DataFrame(
        {
            "ApprovalDate": pd.Timestamp("2014-01-01") + pd.to_timedelta(rng.integers(0, 330, n), unit="D"),
            "GrossApproval": amount,
            "SBAGuaranteedApproval": amount * rng.choice([0.5, 0.75, 0.85], n),
            "InitialInterestRate": rng.normal(6, 1, n).clip(3),
            "FixedorVariableInterestInd": rng.choice(["F", "V"], n),
            "JobsSupported": rng.integers(0, 20, n).astype(float),
            "RevolverStatus": rng.choice(["Y", "N"], n),
            "CollateralInd": rng.choice(["Y", "N"], n),
            "ProcessingMethod": rng.choice(["SBA Express Program", "Preferred Lenders Program"], n),
            "BusinessType": "CORPORATION",
            "BusinessAge": rng.choice(["Existing or more than 2 years old", "Startup, Loan Funds will Open Business"], n),
            "NaicsCode": rng.choice(["722511", "541110"], n),
            "ProjectState": rng.choice(["TX", "CA", "NY"], n),
            "FranchiseCode": pd.Series([None] * n, dtype="string"),
        }
    )


@pytest.fixture(scope="module")
def bundle():
    raw = raw_loans(9000, 0)
    con = duckdb.connect()
    con.register("loans", raw)
    rates = monthly_rates(con)
    x = application_features(raw, rates)
    rng = np.random.default_rng(1)
    z = -3.5 + 1.5 * (x.state == "TX") + 0.8 * x.rate_gap.fillna(0)
    x["charged_off"] = (rng.random(len(x)) < 1 / (1 + np.exp(-z))).astype(int)
    train, stop, check = x.iloc[:5000], x.iloc[5000:7000], x.iloc[7000:]
    models = {"logistic": fit_logistic(train), "lightgbm": fit_boosted(train, stop, 7, 50)}
    final = {k: calibrate(m, check) for k, m in models.items()}
    return {
        "models": final,
        "train_rate": float(train.charged_off.mean()),
        "chosen": "logistic",
        "rates": rates,
        "reference": {c: train[c].mode().iat[0] for c in CATEGORICAL} | {c: float(train[c].median()) for c in NUMERIC},
        "decile_cutoffs": np.quantile(final["logistic"].predict(check), np.linspace(0.1, 0.9, 9)).tolist(),
    }


def test_serving_features_match_the_training_table(tmp_path):
    """The same loan must get the same inputs whether it comes through the training table or the API."""
    con = duckdb.connect()
    con.execute("""CREATE TABLE loans (ApprovalDate DATE, ApprovalFY INT, FirstDisbursementDate DATE, LoanStatus VARCHAR,
        ChargeOffDate DATE, GrossApproval DOUBLE, SBAGuaranteedApproval DOUBLE, InitialInterestRate DOUBLE, JobsSupported DOUBLE,
        FixedorVariableInterestInd VARCHAR, RevolverStatus VARCHAR, CollateralInd VARCHAR, ProcessingMethod VARCHAR,
        BusinessType VARCHAR, BusinessAge VARCHAR, NaicsCode VARCHAR, ProjectState VARCHAR, FranchiseCode VARCHAR)""")
    target = (date(2014, 3, 10), 2014, date(2014, 4, 1), "P I F", None, 120000.0, 90000.0, 6.5, 3.0, "V", "N", "Y",
              "Preferred Lenders Program", "INDIVIDUAL", "New Business or 2 years or less", "541110", "OH", "12345")  # fmt: skip
    earlier = [(date(2014, 2, d), 2014, date(2014, 3, 1), "P I F", None, 50000.0, 25000.0, r, 1.0, "V", "Y", "N",
                "SBA Express Program", "CORPORATION", None, "722511", "TX", None) for d, r in ((3, 5.0), (20, 7.0))]  # fmt: skip
    con.executemany(f"INSERT INTO loans VALUES ({','.join('?' * 18)})", [target, *earlier])
    build(con, None, tmp_path / "f.parquet")
    trained = pd.read_parquet(tmp_path / "f.parquet").query("amount == 120000").reset_index(drop=True)
    app = pd.DataFrame(
        [dict(zip(FIELDS.values(), [target[i] for i in (0, 5, 6, 7, 9, 8, 10, 11, 12, 13, 14, 15, 16, 17)], strict=True))]
    )
    served = Scorer({"models": {"x": None}, "chosen": "x", "rates": monthly_rates(con), "reference": {},
                     "decile_cutoffs": [], "train_rate": 0.02}).features(app)  # fmt: skip
    assert trained.rate_gap.iat[0] == pytest.approx(0.5)
    pd.testing.assert_frame_equal(trained[FEATURES], served[FEATURES], check_dtype=False)


def test_scores_rank_and_explain(bundle):
    scorer = Scorer(bundle)
    tx, ca = scorer.score(pd.DataFrame([APPLICATION, APPLICATION | {"project_state": "CA"}]))
    assert 0 < ca["probability"] < tx["probability"] < 1 and 1 <= ca["risk_decile"] <= tx["risk_decile"] <= 10
    assert tx["reasons"][0]["feature"] == "state" and tx["reasons"][0]["log_odds"] > 0
    assert "state" not in [r["feature"] for r in ca["reasons"]]
    assert tx["warnings"] == []


def test_lightgbm_scores_too_and_a_future_month_is_flagged(bundle):
    (s,) = Scorer(bundle, "lightgbm").score(pd.DataFrame([APPLICATION | {"approval_date": "2031-01-05"}]))
    assert 0 < s["probability"] < 1 and s["warnings"]


def test_api(bundle):
    api.app.dependency_overrides[api.get_scorer] = lambda: Scorer(bundle)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok", "model": "logistic"}
    r = client.post("/score", json=[APPLICATION, APPLICATION | {"project_state": "NY", "revolver": "Y"}])
    assert r.status_code == 200 and len(r.json()["scores"]) == 2
    assert client.post("/score", json=[APPLICATION | {"sba_guaranteed_approval": 2e5}]).status_code == 422
    assert client.post("/score", json=[APPLICATION | {"fixed_or_variable": "X"}]).status_code == 422
    bare = {
        k: APPLICATION[k]
        for k in ("approval_date", "gross_approval", "sba_guaranteed_approval", "fixed_or_variable", "processing_method")
    }
    assert client.post("/score", json=[bare]).status_code == 200
    api.app.dependency_overrides.clear()


def test_cli(bundle, tmp_path, capsys):
    (tmp_path / "m.pkl").write_bytes(pickle.dumps(bundle))
    pd.DataFrame([APPLICATION, APPLICATION | {"project_state": "CA"}]).to_csv(tmp_path / "a.csv", index=False)
    cli.main([str(tmp_path / "a.csv"), "--model", str(tmp_path / "m.pkl")])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and "decile" in lines[0] and "project state" in lines[0]


def test_batch_scores_stay_with_their_application(bundle):
    scorer = Scorer(bundle)
    apps = raw_loans(40, 5)
    batch = [s["probability"] for s in scorer.score(apps)]
    alone = [scorer.score(apps.iloc[[i]])[0]["probability"] for i in range(len(apps))]
    assert batch == pytest.approx(alone)


def test_missing_optional_fields_map_like_the_training_table(bundle):
    app = {k: v for k, v in APPLICATION.items() if k not in ("business_age", "business_type", "naics_code")}
    x = Scorer(bundle).features(pd.DataFrame([app]))
    assert x[["franchise", "business_age", "business_type", "naics2"]].iloc[0].tolist() == [
        "N",
        "existing",
        "unknown",
        "unknown",
    ]

from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from sba_risk.features import CATEGORICAL, FEATURES, build
from sba_risk.metrics import capture_at, paired_bootstrap, scores
from sba_risk.model import calibrate, fit_boosted, fit_logistic

LEAKS = {
    "terminmonths",
    "loanstatus",
    "chargeoffdate",
    "paidinfulldate",
    "bankname",
    "soldsecmrktind",
    "disbursed",
    "approval_fy",
}
LOAN = {
    "ApprovalDate": date(2014, 3, 10), "ApprovalFY": 2014, "FirstDisbursementDate": date(2014, 4, 1), "LoanStatus": "P I F",
    "ChargeOffDate": None, "GrossApproval": 100000.0, "SBAGuaranteedApproval": 75000.0, "InitialInterestRate": 6.0,
    "JobsSupported": 0.0, "FixedorVariableInterestInd": "V", "RevolverStatus": "N", "CollateralInd": "Y",
    "ProcessingMethod": "SBA Express Program", "BusinessType": None, "BusinessAge": None, "NaicsCode": "722511",
    "ProjectState": "TX", "FranchiseCode": None,
}  # fmt: skip


def table(tmp_path, rows, months=36):
    con = duckdb.connect()
    con.execute("""CREATE TABLE loans (ApprovalDate DATE, ApprovalFY INT, FirstDisbursementDate DATE, LoanStatus VARCHAR, ChargeOffDate DATE,
        GrossApproval DOUBLE, SBAGuaranteedApproval DOUBLE, InitialInterestRate DOUBLE, JobsSupported DOUBLE, FixedorVariableInterestInd VARCHAR,
        RevolverStatus VARCHAR, CollateralInd VARCHAR, ProcessingMethod VARCHAR, BusinessType VARCHAR, BusinessAge VARCHAR, NaicsCode VARCHAR,
        ProjectState VARCHAR, FranchiseCode VARCHAR)""")
    con.executemany(f"INSERT INTO loans VALUES ({','.join('?' * len(LOAN))})", [list((LOAN | r).values()) for r in rows])
    build(con, None, tmp_path / "f.parquet", months)
    return pd.read_parquet(tmp_path / "f.parquet").sort_values("amount").reset_index(drop=True)


def test_no_outcome_or_later_column_is_a_feature():
    assert not LEAKS & {f.lower() for f in FEATURES}


def test_label_counts_charge_offs_inside_the_window_only(tmp_path):
    off = {"LoanStatus": "CHGOFF"}
    df = table(tmp_path, [
        off | {"GrossApproval": 1000.0, "ChargeOffDate": date(2017, 4, 1)},  # exactly 36 months
        off | {"GrossApproval": 2000.0, "ChargeOffDate": date(2017, 4, 2)},  # one day late
        {"GrossApproval": 3000.0},
    ])  # fmt: skip
    assert df.charged_off.tolist() == [1, 0, 0]


def test_loans_without_a_full_window_are_left_out(tmp_path):
    late = {"ApprovalDate": date(2023, 9, 1), "ApprovalFY": 2023, "GrossApproval": 1000.0}
    df = table(tmp_path, [
        late | {"FirstDisbursementDate": date(2023, 9, 30)},
        late | {"FirstDisbursementDate": date(2023, 10, 1), "LoanStatus": "CHGOFF", "ChargeOffDate": date(2024, 6, 1)},
        {"LoanStatus": "CANCLD", "FirstDisbursementDate": None},
    ])  # fmt: skip
    assert len(df) == 1 and df.split[0] == "test" and df.charged_off[0] == 0


def test_training_outcomes_are_known_before_the_test_period(tmp_path):
    loan = {"ApprovalDate": date(2018, 9, 1), "ApprovalFY": 2018}
    df = table(tmp_path, [
        loan | {"FirstDisbursementDate": date(2018, 9, 30), "GrossApproval": 1000.0},
        loan | {"FirstDisbursementDate": date(2018, 10, 1), "GrossApproval": 2000.0},
    ])  # fmt: skip
    assert df.amount.tolist() == [1000.0]


def test_rate_gap_uses_only_the_month_before(tmp_path):
    df = table(tmp_path, [
        {"GrossApproval": 1000.0, "ApprovalDate": date(2014, 2, 3), "InitialInterestRate": 5.0},
        {"GrossApproval": 2000.0, "InitialInterestRate": 6.5},
        {"GrossApproval": 3000.0, "InitialInterestRate": 9.0},  # same month: must not affect the row above
    ])  # fmt: skip
    assert pd.isna(df.rate_gap[0]) and df.rate_gap[1] == 1.5 and df.rate_gap[2] == 4.0


@pytest.mark.parametrize("old,new", [("Existing, 5 or more years", "Existing or more than 2 years old"),
                                     ("New, Less than 1 Year old", "New Business or 2 years or less"), (None, "Existing, 5 or more years")])  # fmt: skip
def test_old_and_new_business_age_wording_agree(tmp_path, old, new):
    df = table(tmp_path, [{"BusinessAge": old}, {"BusinessAge": new, "GrossApproval": 200000.0}])
    assert df.business_age[0] == df.business_age[1]


def synthetic(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(size=n) for f in FEATURES if f not in CATEGORICAL})
    for c in CATEGORICAL:
        df[c] = rng.choice(["a", "b", "c"], n)
    z = -3 + shift + df.log_amount + (df.state == "a") * 1.5
    df["charged_off"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df


def test_models_learn_and_calibration_keeps_the_ranking():
    train, stop, check = synthetic(12000, 0), synthetic(5000, 1), synthetic(8000, 2, shift=0.7)
    for model in (fit_logistic(train), fit_boosted(train, stop, 7, 100)):
        raw = model.predict_proba(check[FEATURES])[:, 1]
        p = calibrate(model, check).predict(check)
        assert scores(check.charged_off, p, train.charged_off.mean())["roc_auc"] > 0.75
        assert abs(p.mean() - check.charged_off.mean()) < 0.002 < abs(raw.mean() - check.charged_off.mean())
        assert (np.argsort(raw, kind="stable") == np.argsort(p, kind="stable")).mean() > 0.99


def test_unseen_category_is_scored():
    train = synthetic(4000, 0)
    odd = synthetic(5, 3).assign(state="never seen")
    for model in (fit_logistic(train), fit_boosted(train, synthetic(2000, 1), 7, 100)):
        assert np.isfinite(model.predict_proba(odd[FEATURES])).all()


def test_metrics():
    y, p = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1]), np.linspace(1, 0, 10)
    assert capture_at(y, p) == 0.5
    same = paired_bootstrap(np.tile(y, 5), np.tile(p, 5), np.tile(p, 5), np.repeat(np.arange(5), 10), draws=20)
    assert same["diff"] == same["low"] == same["high"] == 0

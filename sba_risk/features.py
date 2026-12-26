"""Turn the staged loan table into one labelled feature table. Only what a lender knows at approval goes in.

The columns left out, and why, are listed in notes/data-profile.md.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SNAPSHOT = "2026-09-30"
TEST_START = "2021-10-01"  # training and validation outcomes must be known before the first test loan is approved
NUMERIC = ["log_amount", "guarantee_share", "rate_gap", "jobs", "log_amount_per_job"]
CATEGORICAL = [
    "fixed_or_variable",
    "revolver",
    "collateral",
    "program",
    "business_type",
    "business_age",
    "naics2",
    "naics3",
    "state",
    "franchise",
]
FEATURES = NUMERIC + CATEGORICAL

# The wording of BusinessAge changed during 2018, so both versions map to the coarser groups of the new one.
# "Change of Ownership" only exists from 2018. Those businesses were already running, so they count as existing.
# A blank is filled with the most common group: blanks seem to appear after a loan goes bad (25% of them were charged off,
# against 7% for "Unanswered"), so a blank must not be visible to the model.
BUSINESS_AGE = """CASE
    WHEN BusinessAge IS NULL THEN 'existing'
    WHEN BusinessAge LIKE 'Existing%' OR BusinessAge LIKE 'Less than % years old but at least %' OR BusinessAge = 'Change of Ownership' THEN 'existing'
    WHEN BusinessAge LIKE 'New%' THEN 'new'
    WHEN BusinessAge LIKE 'Startup%' THEN 'startup'
    ELSE 'unknown' END"""

PROGRAM = """CASE
    WHEN ProcessingMethod ILIKE '%CAPLine%' OR ProcessingMethod LIKE '%EWCP%' OR ProcessingMethod LIKE 'Export%' OR ProcessingMethod LIKE 'International Trade%' THEN 'trade_or_line'
    WHEN ProcessingMethod LIKE 'Community Advantage%' THEN 'community_advantage'
    WHEN ProcessingMethod LIKE '%Express%' THEN 'express'
    WHEN ProcessingMethod LIKE 'Preferred%' THEN 'preferred'
    WHEN ProcessingMethod = '7a General' OR ProcessingMethod LIKE 'Certified%' THEN 'general'
    ELSE 'other' END"""

# Interest rates follow the market, so the raw rate mostly tells the model the year. rate_gap compares a loan with
# the median rate of same-type loans approved in the calendar month before it, which a lender would already know.
# The model's inputs, written once and used both to build the training table and to score new applications, so
# the two can't drift apart. `usual_rate` comes from the `monthly` table joined in by each query.
COLUMNS = """
    GrossApproval AS amount,
    ln(GrossApproval) AS log_amount,
    SBAGuaranteedApproval / GrossApproval AS guarantee_share,
    CASE WHEN InitialInterestRate > 0 THEN InitialInterestRate - usual_rate END AS rate_gap,
    JobsSupported AS jobs,
    ln(GrossApproval / greatest(JobsSupported, 1)) AS log_amount_per_job,
    FixedorVariableInterestInd AS fixed_or_variable, RevolverStatus AS revolver, CollateralInd AS collateral,
    {program} AS program, coalesce(BusinessType, 'unknown') AS business_type, {business_age} AS business_age,
    coalesce(left(NaicsCode, 2), 'unknown') AS naics2, coalesce(left(NaicsCode, 3), 'unknown') AS naics3,
    coalesce(ProjectState, 'unknown') AS state, CASE WHEN FranchiseCode IS NULL THEN 'N' ELSE 'Y' END AS franchise"""

MONTHLY = """
    SELECT date_trunc('month', ApprovalDate) + INTERVAL 1 MONTH AS month, FixedorVariableInterestInd AS fv, median(InitialInterestRate) AS usual_rate
    FROM loans WHERE InitialInterestRate > 0 GROUP BY ALL"""

QUERY = """
WITH monthly AS ({monthly})
SELECT ApprovalDate AS approval_date, ApprovalFY AS approval_fy, FirstDisbursementDate AS disbursed,
    CASE WHEN ApprovalFY <= 2016 THEN 'train' WHEN ApprovalFY <= 2018 THEN 'validation'
         WHEN ApprovalFY <= 2021 THEN 'covid' ELSE 'test' END AS split,
    (LoanStatus = 'CHGOFF' AND ChargeOffDate <= FirstDisbursementDate + INTERVAL {months} MONTH)::int AS charged_off,
    {columns}
FROM loans LEFT JOIN monthly ON month = date_trunc('month', ApprovalDate) AND fv = FixedorVariableInterestInd
WHERE LoanStatus IN ('P I F', 'CHGOFF', 'EXEMPT') AND FirstDisbursementDate >= ApprovalDate
    AND FirstDisbursementDate + INTERVAL {months} MONTH <= DATE '{snapshot}'
    AND (ApprovalFY > 2018 OR FirstDisbursementDate + INTERVAL {months} MONTH < DATE '{test_start}')
    AND NOT (LoanStatus = 'CHGOFF' AND ChargeOffDate IS NULL)
    AND ApprovalFY BETWEEN 2010 AND 2023
"""

# New applications: the same columns, with the market rate taken from the table saved at training time. A month
# after the last one in that table uses the latest rate known, and the caller is told.
SERVE = """
WITH latest AS (SELECT max(month) AS last FROM monthly)
SELECT {columns}, date_trunc('month', ApprovalDate) > last AS rate_month_missing
FROM applications CROSS JOIN latest
LEFT JOIN monthly ON month = least(date_trunc('month', ApprovalDate), last) AND fv = FixedorVariableInterestInd
ORDER BY row_id
"""


def build(
    con: duckdb.DuckDBPyConnection, loans: Path | None, out: Path, months: int = 36, test_start: str = TEST_START
) -> None:
    """Write the feature table. Pass loans=None if `con` already has a table or view called loans.

    `test_start=SNAPSHOT` keeps every loan whose window has closed, for checking a trained model against a longer
    window. Such a table is not for training: its later validation outcomes were not known when the test period began.
    """
    if loans is not None:
        con.execute(f"CREATE VIEW loans AS SELECT * FROM '{loans.as_posix()}'")
    query = QUERY.format(monthly=MONTHLY, columns=columns(), months=months, snapshot=SNAPSHOT, test_start=test_start)
    con.execute(f"COPY ({query}) TO '{out.as_posix()}' (FORMAT parquet)")


def columns() -> str:
    return COLUMNS.format(program=PROGRAM, business_age=BUSINESS_AGE)


def monthly_rates(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The median rate by month and rate type, keyed by the month it applies to. Saved with the model for scoring."""
    return con.sql(MONTHLY).df()


def application_features(applications: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """Raw application fields (SBA column names) to model inputs, through the same SQL as the training table."""
    con = duckdb.connect()
    # Joins don't keep row order, and a score must go back to the application it belongs to.
    con.register("applications", applications.assign(row_id=range(len(applications))))
    con.register("monthly", rates)
    return con.sql(SERVE.format(columns=columns())).df()

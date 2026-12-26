"""Print the tables behind notes/data-profile.md.

python scripts/profile.py --loans F:/mission-ml/data/sba/loans_7a.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

# Disbursed loans with a usable outcome and at least 36 months of follow-up before the 2026-09-30 snapshot.
POPULATION = """
CREATE TEMP TABLE pop AS
SELECT *, (LoanStatus = 'CHGOFF' AND datediff('day', FirstDisbursementDate, ChargeOffDate) <= 1096)::int AS y36
FROM loans
WHERE LoanStatus IN ('P I F', 'CHGOFF', 'EXEMPT')
  AND FirstDisbursementDate >= ApprovalDate
  AND FirstDisbursementDate <= DATE '2023-09-30'
  AND NOT (LoanStatus = 'CHGOFF' AND ChargeOffDate IS NULL)
  AND ApprovalFY >= 2010
"""

QUERIES = {
    "status": """SELECT LoanStatus, count(*) AS n, count(FirstDisbursementDate) AS disbursed, count(ChargeOffDate) AS charge_off_date
        FROM loans GROUP BY 1 ORDER BY n DESC""",
    "coverage by approval year": """SELECT ApprovalFY, count(*) AS n, round(100 * avg((LoanStatus = 'CANCLD')::int), 1) AS cancelled_pct,
        round(100 * avg((InitialInterestRate IS NULL)::int)) AS rate_null_pct, round(100 * avg((NaicsCode IS NULL)::int)) AS naics_null_pct
        FROM loans GROUP BY 1 ORDER BY 1""",
    "charge-off by months since first disbursement": """SELECT ApprovalFY, count(*) AS disbursed,
        round(100 * avg((LoanStatus = 'CHGOFF' AND datediff('day', FirstDisbursementDate, ChargeOffDate) <= 1096)::int), 2) AS pct_36m,
        round(100 * avg((LoanStatus = 'CHGOFF' AND datediff('day', FirstDisbursementDate, ChargeOffDate) <= 1826)::int), 2) AS pct_60m,
        round(100 * avg((LoanStatus = 'CHGOFF')::int), 2) AS pct_ever,
        round(100 * avg((FirstDisbursementDate <= DATE '2023-09-30')::int), 1) AS has_36m_followup_pct
        FROM loans WHERE FirstDisbursementDate IS NOT NULL AND ApprovalFY >= 2003 GROUP BY 1 ORDER BY 1""",
    "proposed splits": """SELECT CASE WHEN ApprovalFY <= 2016 THEN '1 train 2010-2016' WHEN ApprovalFY <= 2018 THEN '2 validation 2017-2018'
        WHEN ApprovalFY <= 2021 THEN '3 covid 2019-2021' ELSE '4 test 2022-2023' END AS split, count(*) AS n, sum(y36) AS charged_off,
        round(100 * avg(y36), 2) AS pct, count(*) FILTER (FirstDisbursementDate > DATE '2018-09-30') AS label_after_test_start
        FROM pop GROUP BY 1 ORDER BY 1""",
    "sold on the secondary market, 2010-2019": """SELECT SoldSecMrktInd, count(*) AS n, round(100 * avg((LoanStatus = 'CHGOFF')::int), 1) AS pct
        FROM loans WHERE ApprovalFY BETWEEN 2010 AND 2019 AND FirstDisbursementDate IS NOT NULL GROUP BY 1 ORDER BY 1""",
    "business age missing, 2016-2020": """SELECT ApprovalFY, count(*) AS n, round(100 * avg((LoanStatus = 'CHGOFF')::int), 1) AS pct
        FROM loans WHERE BusinessAge IS NULL AND ApprovalFY BETWEEN 2016 AND 2020 AND FirstDisbursementDate IS NOT NULL
        GROUP BY 1 ORDER BY 1""",
    "business age wording and mean rate": """SELECT ApprovalFY, count(*) FILTER (BusinessAge = 'Existing, 5 or more years') AS five_plus,
        count(*) FILTER (BusinessAge = 'Existing or more than 2 years old') AS two_plus, round(avg(InitialInterestRate), 2) AS mean_rate
        FROM pop GROUP BY 1 ORDER BY 1""",
    "odd loan terms by outcome": """SELECT LoanStatus, count(*) AS n,
        round(100 * avg((TermInMonths % 12 <> 0)::int), 1) AS not_whole_years_pct FROM pop GROUP BY 1 ORDER BY 1""",
    "charge-off by whole-year term": """SELECT TermInMonths % 12 = 0 AS whole_years, count(*) AS n, round(100 * avg(y36), 2) AS pct
        FROM pop GROUP BY 1 ORDER BY 1""",
    "charge-off by disbursement quarter, test years": """SELECT date_trunc('quarter', FirstDisbursementDate)::date AS quarter,
        count(*) AS n, round(100 * avg(y36), 2) AS pct FROM pop WHERE FirstDisbursementDate >= DATE '2021-10-01'
        GROUP BY 1 ORDER BY 1""",
    "most common paid-in-full dates": """SELECT PaidInFullDate, count(*) AS n FROM loans WHERE PaidInFullDate IS NOT NULL
        GROUP BY 1 ORDER BY n DESC LIMIT 4""",
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--loans", type=Path, required=True)
    args = ap.parse_args()
    con = duckdb.connect()
    con.execute("SET memory_limit='800MB'; SET threads=2")
    con.execute(f"CREATE VIEW loans AS SELECT * FROM '{args.loans.as_posix()}'")
    con.execute(POPULATION)
    for title, query in QUERIES.items():
        print(f"\n{title}")
        con.sql(query).show(max_rows=60)


if __name__ == "__main__":
    main()

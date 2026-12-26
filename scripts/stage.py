"""Load the SBA 7(a) FOIA CSVs into one typed parquet file, without borrower names or street addresses.

python scripts/stage.py --raw data/raw --out data/loans_7a.parquet
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import duckdb

# Sole proprietors are private people, and neither field is a usable predictor.
DROP = ("BorrName", "BorrStreet", "BankStreet")
DATES = ("AsOfDate", "ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate")
NUMBERS = (
    "GrossApproval",
    "SBAGuaranteedApproval",
    "InitialInterestRate",
    "TermInMonths",
    "GrossChargeOffAmount",
    "JobsSupported",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tmp", type=Path, default=Path(tempfile.gettempdir()) / "sba-duck", help="DuckDB spill folder")
    args = ap.parse_args()

    con = duckdb.connect()
    con.execute(
        f"SET memory_limit='800MB'; SET threads=2; SET preserve_insertion_order=false; SET temp_directory='{args.tmp.as_posix()}'"
    )
    source = f"read_csv('{(args.raw / 'FOIA_7a_*.csv').as_posix()}', all_varchar=true, header=true, filename=true)"
    names = [c for c in con.sql(f"SELECT * FROM {source} LIMIT 0").columns if c not in DROP]
    cols, failed = [], []
    for c in names:
        text = f"nullif(trim(\"{c}\"), '')"
        if c == "filename":
            cols.append("regexp_extract(filename, 'FY[0-9]+_[A-Za-z0-9]+') AS source_file")
        elif c in DATES or c in NUMBERS or c == "ApprovalFY":
            kind = "DATE" if c in DATES else "INTEGER" if c == "ApprovalFY" else "DOUBLE"
            cols.append(f'try_cast({text} AS {kind}) AS "{c}"')
            failed.append(f'count(*) FILTER ({text} IS NOT NULL AND try_cast({text} AS {kind}) IS NULL) AS "{c}"')
        else:
            cols.append(f'{text} AS "{c}"')
    bad = con.sql(f"SELECT count(*) AS rows, {', '.join(failed)} FROM {source}")
    print("values that did not parse:", dict(zip(bad.columns, bad.fetchall()[0], strict=True)))
    con.execute(f"COPY (SELECT {', '.join(cols)} FROM {source}) TO '{args.out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    print(
        con.sql(
            f"SELECT source_file, count(*) AS n, min(ApprovalDate), max(ApprovalDate) FROM '{args.out.as_posix()}' GROUP BY 1 ORDER BY 1"
        )
    )


if __name__ == "__main__":
    main()

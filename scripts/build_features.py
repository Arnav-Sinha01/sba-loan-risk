"""python scripts/build_features.py --loans F:/mission-ml/data/sba/loans_7a.parquet --out F:/mission-ml/data/sba/features_36m.parquet

Also writes monthly_rates.parquet next to the table: the market rate by month, which scoring needs for rate_gap.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sba_risk.features import SNAPSHOT, build, monthly_rates  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--loans", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--months", type=int, default=36)
ap.add_argument("--check-only", action="store_true", help="keep every closed window (for the 60-month check, not training)")
args = ap.parse_args()
con = duckdb.connect()
con.execute("SET memory_limit='700MB'; SET threads=2; SET preserve_insertion_order=false")
build(con, args.loans, args.out, args.months, **({"test_start": SNAPSHOT} if args.check_only else {}))
monthly_rates(con).to_parquet(args.out.with_name("monthly_rates.parquet"), index=False)
con.sql(f"""SELECT split, count(*) AS loans, sum(charged_off) AS charged_off, round(100 * avg(charged_off), 2) AS pct,
    round(avg((rate_gap IS NULL)::int), 4) AS no_rate_gap, round(avg(rate_gap), 3) AS mean_rate_gap
    FROM '{args.out.as_posix()}' GROUP BY 1 ORDER BY min(approval_fy)""").show()

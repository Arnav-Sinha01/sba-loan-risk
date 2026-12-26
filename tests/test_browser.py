import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from test_serving import APPLICATION, bundle, raw_loans  # noqa: F401  (shared fixture and data)

from sba_risk.browser import export
from sba_risk.score import FIELDS, Scorer

SCORER_JS = Path(__file__).resolve().parents[1] / "docs" / "scorer.js"
NODE = shutil.which("node")

EDGE_CASES = [
    APPLICATION,
    APPLICATION | {"approval_date": "2031-01-05"},  # after the last month in the rate table
    APPLICATION | {"franchise_code": "S4321", "project_state": "ZZ", "naics_code": "999999"},
    APPLICATION | {"processing_method": "CAPLines", "revolver": "Y", "fixed_or_variable": "F"},
    APPLICATION | {"processing_method": "Community Advantage Initiative", "business_age": "Unanswered"},
    APPLICATION | {"business_age": "Less than 2 years old but at least 1 year", "collateral": "N"},
    {k: v for k, v in APPLICATION.items() if k not in ("jobs_supported", "business_age", "naics_code")},
]


def applications() -> list[dict]:
    """The edge cases above, plus 300 loans drawn like the training data, under the API's field names."""
    sample = raw_loans(300, 5).rename(columns={v: k for k, v in FIELDS.items()})
    sample["approval_date"] = sample["approval_date"].dt.strftime("%Y-%m-%d")
    rows = json.loads(sample.to_json(orient="records"))
    return EDGE_CASES + rows


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_scores_like_the_service(bundle, tmp_path):  # noqa: F811
    apps = applications()
    (tmp_path / "model.json").write_text(json.dumps(export(bundle)))
    (tmp_path / "apps.json").write_text(json.dumps(apps))
    run = subprocess.run(
        [NODE, str(SCORER_JS), str(tmp_path / "model.json"), str(tmp_path / "apps.json")],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    page = json.loads(run.stdout)
    service = Scorer(bundle).score(pd.DataFrame(apps))

    assert len(page) == len(service) == len(apps)
    for app, got, want in zip(apps, page, service, strict=True):
        assert got["probability"] == pytest.approx(want["probability"], rel=1e-9), app
        assert got["risk_decile"] == want["risk_decile"], app
        assert got["warnings"] == want["warnings"], app
        assert [r["feature"] for r in got["reasons"]] == [r["feature"] for r in want["reasons"]], app
        for a, b in zip(got["reasons"], want["reasons"], strict=True):
            assert a["log_odds"] == pytest.approx(b["log_odds"], abs=1e-3)


def test_only_the_logistic_model_exports(bundle):  # noqa: F811
    with pytest.raises(ValueError):
        export(bundle | {"chosen": "lightgbm"})

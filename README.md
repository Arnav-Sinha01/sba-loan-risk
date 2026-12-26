# SBA 7(a) loan risk

Predicts whether an SBA 7(a) loan will be charged off within 36 months of its first disbursement, using only what the
lender knows on the day the loan is approved. Trained on loans approved in 2010 to 2016, tuned on 2017 and 2018, and
tested once on 2022 and 2023. The data is the public [SBA 7(a) FOIA file](https://data.sba.gov/dataset/7a-504-foia),
snapshot of 30 September 2026.

On the test years the chosen model, a logistic regression, puts 33% of the charge-offs in its riskiest tenth of loans,
where loans fail about 50 times as often as in its safest tenth (PR-AUC 0.080 against 0.025 for a random ranking). It
comes with a scoring API and a command-line tool that give each application a calibrated probability, a risk decile and
the three inputs that raised its score the most. The [model card](MODEL_CARD.md) has the short version.

[Try it in the browser](https://arnav-sinha01.github.io/sba-loan-risk/). The page scores an application with the
same model, from a 14 KB file of weights, and nothing typed into it is sent anywhere.

![Scoring three example applications on the demo page](docs/demo.gif)

## Results

Scored once on the test years, loans approved from October 2021 to September 2023: 87,605 loans, of which 2.5% were
charged off within 36 months.

| Test, 2022 to 2023 | Logistic regression (chosen) | LightGBM |
|---|---:|---:|
| PR-AUC (ranking at random scores 0.025) | 0.080 | 0.067 |
| ROC-AUC | 0.756 | 0.759 |
| Charge-offs found in the riskiest 10% of loans | 33.1% | 31.1% |
| Brier skill against the training rate | 0.024 | 0.020 |
| Mean predicted rate over actual rate | 0.73 | 0.71 |

The simpler model was chosen before the test was run, and the test agrees. On FY2018 LightGBM was ahead by 0.003 PR-AUC
with a 95% interval of -0.002 to 0.009, which includes zero, so the rule kept logistic regression. On the test years
LightGBM is behind by 0.013 (0.010 to 0.017). On FY2017 LightGBM had looked far better (0.077 against 0.049). Most of that
lead came from one group: loans of exactly $150,000 with an 85% guarantee, 2,555 of them in FY2017 with 6.5% charged
off (11.9% for franchises). Without them the gap is 0.056 against 0.049. In FY2018 the group was half the size and
less risky (1,276 loans, 5.9%), and the lead had mostly gone. LightGBM had found a real pocket of risk that shrank. The
other 0.007 may be optimism from tuning on FY2017 or a change between years, and I can't separate the two.

The ranking holds up better than the level. On the test years the actual charge-off rate rises with every tenth of the
logistic model's scores, from 0.16% in the safest tenth to 8.37% in the riskiest, where a loan is about 50 times as
likely to be charged off. The probabilities are off, though. The two safest tenths are predicted too high and the other
eight too low, so on these years the model is too low overall (they charged off at 2.5%, against 1.8% in the years it
learned from) and its scores are not spread out enough.

| Tenth of test loans, safest to riskiest | Predicted | Actual |
|---|---:|---:|
| 1 | 0.31% | 0.16% |
| 2 | 0.54% | 0.33% |
| 3 | 0.74% | 0.83% |
| 4 | 0.94% | 1.26% |
| 5 | 1.18% | 1.55% |
| 6 | 1.46% | 1.78% |
| 7 | 1.81% | 2.58% |
| 8 | 2.30% | 3.64% |
| 9 | 3.14% | 4.81% |
| 10 | 6.01% | 8.37% |

The calibration was not refitted on test outcomes. In use, the fix is to refit the intercept on the most recent loans
whose 36 months have ended, and that drift is what monitoring has to watch for.

The COVID years (2019 to 2021, 127,192 loans, 1.2% charged off) went the other way: relief payments probably kept loans
afloat, the logistic model predicted 1.64 times the actual rate, and its Brier score was no better than a constant
forecast. Its ranking held (ROC-AUC 0.755, 31.3% of charge-offs in the riskiest tenth). LightGBM ranked those years
better: PR-AUC 0.044 against 0.033 (+0.011, 0.006 to 0.018), ROC-AUC 0.792 against 0.755, and 38.8% of charge-offs in
its riskiest tenth against 31.3%. So the choice between the two depends on the period, and on a COVID-like stretch
the rule would have picked the wrong one.

### Longer window

Many loans fail after month 36. Scored on FY2018 loans (FY2017 is left out because it tuned LightGBM), the same logistic
models against both windows. Both were trained on the 36-month label.

| FY2018 loans | Charged off | Model | ROC-AUC | Found in the riskiest 10% |
|---|---:|---|---:|---:|
| Within 36 months | 1.8% | Logistic (chosen) | 0.731 | 28.7% |
| | | LightGBM | 0.755 | 29.3% |
| Within 60 months | 4.8% | Logistic (chosen) | 0.696 | 21.8% |
| | | LightGBM | 0.721 | 25.1% |

About 62% of the charge-offs within 60 months happen after month 36. The models still rank them above chance, but less
sharply. LightGBM holds up better on the longer window, though no interval was computed for this check, so it is a
hint rather than a result. Either way, a lender who cares about the full life of the loan should train on the longer
window and accept an older test period.

### Smaller findings

- LightGBM without business age scored 0.0525 PR-AUC on FY2018, against 0.0514 with it, so the column adds nothing once
  its blanks are filled. It was kept because the rule for inputs was fixed before training.
- Before calibration the logistic model predicted 0.78 times the FY2018 rate. The fitted slope is 0.966, so the
  correction is almost all intercept.

Every figure above comes from `results/validation.json`, `results/final.json` and `results/sensitivity_60m.json`. The
saved models' SHA-256 starts `c0282b49b3f0`.

## The question, and why it is framed this way

A loan that is still open can't be called good or bad yet, and a loan approved in 2023 has had far less time to fail
than one from 2013. So the outcome is fixed in length: charged off within 36 months of first disbursement, counted
only for loans that have been disbursed and whose 36 months had ended by the snapshot date.

36 months is the longest window that still leaves recent loans to test on. A 60-month window would end the newest
complete year at about 2020. How the model does against 60 months is checked separately (see below).

Two things about the label. The charge-off date is when the SBA wrote the loan off, some time after the borrower
stopped paying. And loans cancelled before disbursement are left out, so a score is the risk given that the loan goes
ahead.

## Splits

Every split is by approval year, never by random sample, because a lender scores the next year's loans with a model
fitted on earlier ones.

| Split | Approval years | Loans | Charged off within 36 months |
|---|---|---:|---:|
| Train | 2010 to 2016 | 321,525 | 1.78% |
| Validation | 2017 to 2018 | 102,607 | 1.95% |
| COVID years, reported apart | 2019 to 2021 | 127,192 | 1.15% |
| Test | 2022 to 2023 | 87,605 | 2.53% |

A model in use from October 2021 can only learn from loans whose 36 months had already ended, so train and
validation keep loans disbursed by 30 September 2018. That rule drops 850 train and 7,603 validation loans and is the
reason 2019 to 2021 can't be trained on. Those years also had pandemic relief payments, so their low rate is reported
but not read as low risk.

FY2017 picks the settings and the number of trees, FY2018 compares the two models and fits the calibration, and the
COVID and test years are scored once by `scripts/evaluate.py`, which refuses to run a second time over an existing
result.

## Inputs, and what was left out

Every input has to be known on the approval date. The snapshot was taken years later, so each one was checked for
values that change after a loan goes bad.

| Input | Source column | Known at approval? |
|---|---|---|
| Loan amount (log) | GrossApproval | Yes |
| Share guaranteed by the SBA | SBAGuaranteedApproval / GrossApproval | Yes |
| Rate against the market | InitialInterestRate minus the median rate of same-type loans approved the month before | Yes, both parts are known by then |
| Jobs supported, amount per job | JobsSupported | Yes, self-reported on the application |
| Fixed or variable rate, revolving line, collateral | FixedorVariableInterestInd, RevolverStatus, CollateralInd | Yes |
| Delivery program | ProcessingMethod, grouped | Yes |
| Business type and age | BusinessType, BusinessAge | Yes, with blanks filled (below) |
| Industry sector and subsector | NaicsCode, first 2 and 3 digits | Yes |
| State, franchise | ProjectState, FranchiseCode | Yes |

Left out on purpose:

| Column | Why |
|---|---|
| TermInMonths | Rewritten after a loan fails. Its term is not a whole number of years for 86.1% of charged-off loans and 13.2% of paid ones, and loans with whole-year terms charge off at 0.25% against 8.42% for the rest. It would be one of the strongest inputs and almost all of that strength is leak. |
| SoldSecMrktInd | Set after approval. "N" appears on 111 loans from 2010 to 2019 and 84.7% of them were charged off. |
| A blank BusinessAge | Blanks seem to appear after a loan goes bad: 25.4% of the 1,325 blanks from 2010 to 2018 were charged off, against 6.8% of loans marked "Unanswered". Blanks are filled with the most common answer, so the model can't see them. |
| Bank name and other bank columns | The bank the loan sits with now, not necessarily the one that approved it. |
| Raw interest rate | Mostly tells the model the year (a mean of 6.0% to 6.6% in 2010 to 2017, 10.0% in 2023). The gap to the month before is used instead. |

The full data profile, including the checks that found nothing, is in [notes/data-profile.md](notes/data-profile.md).

## Models

A logistic regression (numeric inputs scaled, categories one-hot with rare levels pooled) and LightGBM (native
categorical splits, smoothed). Neither model is given a charge-off rate per category, so no outcome information leaks
across years. LightGBM is kept only if its PR-AUC gain over logistic regression on FY2018 has a 95% interval above
zero, with the interval from resampling whole approval weeks, since loans approved in the same week share conditions.
The chosen model's log-odds are then rescaled with one slope and one intercept fitted on FY2018, which changes its
probabilities but not its ranking.

The test years have a higher charge-off rate (2.53%) than the years the model learned from. The calibration is not
refitted on test outcomes. How far off it is on the test years is reported as found.

## Scoring new applications

The API and the CLI compute inputs with the same SQL that builds the training table (`sba_risk/features.py`), and a
test checks that a loan gets identical inputs through either path.

```bash
pip install -e ".[api]"
SBA_RISK_MODEL=path/to/models.pkl uvicorn sba_risk.api:app --host 127.0.0.1 --port 8010
```

```bash
curl -s http://127.0.0.1:8010/score -H "Content-Type: application/json" -d '[{
  "approval_date": "2024-03-12", "gross_approval": 150000, "sba_guaranteed_approval": 127500,
  "initial_interest_rate": 11.5, "fixed_or_variable": "V", "jobs_supported": 4, "revolver": "N",
  "collateral": "Y", "processing_method": "SBA Express Program", "business_type": "CORPORATION",
  "business_age": "Existing or more than 2 years old", "naics_code": "722511", "project_state": "TX"}]'
```

Each score has the probability, how many times the 2010 to 2016 average that is, a decile against FY2018 approvals
(10 is the riskiest tenth), and up to three reasons. A reason is an input whose swap for a typical loan's value lowers
the predicted risk the most. These are meant to help an underwriter see what the model is reacting to. They are not
the adverse-action reasons a lender must give an applicant, which need their own review.

For an approval month after the last month in the saved rate table, the latest known market rate is used and the
response carries a warning.

`sba-risk examples/applications.csv --model path/to/models.pkl` scores a CSV (three made-up applications here) with
either the API field names or the FOIA column names.

### In the browser

A logistic model is a sum of weights, so it doesn't need a server. `scripts/export_browser.py` writes the chosen model
to `docs/model.json`: the intercept, each number's median, mean, scale and weight, one weight per category (and one for
a category it never saw), the calibration, the decile cutoffs, the typical-loan values and the monthly rate table.
`docs/scorer.js` repeats the input rules from `features.py` and scores from that file. `tests/test_browser.py` runs it
with Node against the Python scorer on 307 applications, including a month after the rate table ends, an unseen state
and industry, and missing fields, and fails if any probability, decile or reason differs. On the real model the
largest difference over the example applications is 2e-15. When two inputs' reasons tie to 9 decimals, both scorers
list the earlier input first, so the page and the API always name the same reasons.

```bash
python scripts/export_browser.py --model path/to/models.pkl    # writes docs/model.json and docs/results.json
python -m http.server --directory docs 8000                    # then open http://127.0.0.1:8000
```

## Reproduce

Python 3.10 or later. The CSVs are about 870 MB and stay out of the repo.

```bash
pip install -e ".[api,dev]"
# first download the four FOIA_7a_*.csv files from the link above into data/raw
# (notes/SHA256SUMS has the checksums of the 30 September 2026 files used here)
python scripts/stage.py --raw data/raw --out data/loans_7a.parquet
python scripts/profile.py --loans data/loans_7a.parquet      # the numbers in notes/data-profile.md
python scripts/build_features.py --loans data/loans_7a.parquet --out data/features_36m.parquet
python scripts/train.py --features data/features_36m.parquet --out data/run
python scripts/evaluate.py --features data/features_36m.parquet --models data/run/models.pkl
pytest -q
```

The tests run on made-up loans and need no download.

## Limits

- The data is a snapshot, and a field corrected years after approval would look like it was known at approval. Term,
  the secondary-market flag and blank business ages were caught this way. Others may not have been.
- Jobs supported is self-reported and never checked, and it is zero for up to 18.5% of loans in a year.
- About 9% of the disbursed 2023 approvals were disbursed after 30 September 2023 and are not in the test, which
  slightly favours loans that disburse quickly.
- The model scores the loan, not the lender. Lender identity was left out because the bank columns describe the
  current holder.
- Nothing here has been checked for fairness across protected groups, which the data does not record.

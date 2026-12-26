# Model card: SBA 7(a) early charge-off risk

## What it does

Gives a loan approved under the SBA 7(a) program a probability of being charged off within 36 months of its first
disbursement, from what the lender knows on the approval date. Meant to help rank applications for a closer look and
to watch a portfolio's risk mix. Not meant to approve or decline anyone on its own, and its reasons are not
adverse-action notices.

## Model

Logistic regression on 15 inputs (5 numeric, 10 categorical; see the README for each one and why it is known at
approval), with its log-odds rescaled on FY2018 loans. Chosen over LightGBM by a rule fixed before training: LightGBM
had to beat it on FY2018 PR-AUC with a 95% interval above zero, and it didn't.

## Data

SBA 7(a) FOIA file, snapshot of 30 September 2026. Disbursed loans approved in fiscal years 2010 to 2023 whose 36
months ended by the snapshot. Train 2010 to 2016 (321,525 loans), validation 2017 to 2018 (102,607), COVID years 2019
to 2021 reported apart (127,192), test 2022 to 2023 (87,605).

## How well it works

| | Test, 2022 to 2023 | COVID years, 2019 to 2021 |
|---|---:|---:|
| Charge-off rate | 2.53% | 1.15% |
| PR-AUC | 0.080 | 0.033 |
| ROC-AUC | 0.756 | 0.755 |
| Charge-offs in the riskiest 10% | 33.1% | 31.3% |
| Mean predicted over actual | 0.73 | 1.64 |

The ranking was steady across both periods. The level was not: too low by about a quarter on the test years, and too
high by about two thirds during COVID, when relief payments probably kept loans afloat.

LightGBM, the model not chosen, ranked the COVID years better: PR-AUC 0.044, ROC-AUC 0.792, and 38.8% of charge-offs
in its riskiest tenth. On the test years it was behind (PR-AUC 0.067, 31.1%).

## Known limits

- Probabilities drift with economic conditions. Refit the intercept on the most recent loans whose 36 months have ended
  before trusting the level, and watch predicted against actual by approval quarter.
- About 62% of the charge-offs within 60 months come after month 36. On those the model ranks less well (ROC-AUC 0.696
  against 0.731 on FY2018 loans). LightGBM keeps more of its ranking there (0.721, 25.1% in the riskiest tenth against
  21.8%), with no interval computed.
- The data is a later snapshot. Three columns were found to change after loans went bad (term, the secondary-market
  flag, blank business ages) and were left out. Others could exist.
- Jobs supported is self-reported and unchecked.
- No protected attributes are in the data, so nothing has been checked for fairness across them. State and industry
  are inputs and can act as proxies; check before any use that affects applicants.
- Loans disbursed after 30 September 2023 (about 9% of the 2023 approvals) are not in the test.

## Files

`results/validation.json` (choice and calibration), `results/final.json` (the one test run),
`results/sensitivity_60m.json` (the 60-month check). The test script refuses to overwrite `final.json`.

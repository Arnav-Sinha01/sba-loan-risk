# SBA 7(a) data profile

Source: [SBA 7(a) & 504 FOIA](https://data.sba.gov/dataset/7a-504-foia), four 7(a) files, snapshot of 30 September 2026.
Every number here comes from `scripts/profile.py`, run on the output of `scripts/stage.py`.

There are 1,976,761 loans approved from October 1990 to September 2026. All dates and numbers parsed. Borrower names and
street addresses are dropped when the files are loaded, because many borrowers are sole proprietors.

## Outcome

| Status | Loans | Meaning |
|---|---:|---|
| P I F | 1,189,078 | paid in full |
| EXEMPT | 298,239 | disbursed, still open |
| CANCLD | 245,627 | cancelled, no disbursement date |
| CHGOFF | 222,294 | charged off |
| COMMIT | 21,523 | not disbursed yet |

Later loans have had less time to fail, so "ever charged off" can't be compared across years. A fixed window can.

| Approval year | Within 36 months | Within 60 months | Ever |
|---|---:|---:|---:|
| 2007 | 14.76% | 28.00% | 36.74% |
| 2010 | 2.47% | 5.12% | 9.18% |
| 2013 | 1.35% | 3.22% | 6.00% |
| 2016 | 2.14% | 3.97% | 7.24% |
| 2019 | 1.69% | 4.05% | 7.02% |
| 2021 | 0.80% | not complete | 3.20% |
| 2022 | 1.97% | not complete | 4.67% |

## Proposed target

Charged off within 36 months of first disbursement, for disbursed loans only. The latest usable disbursement date is
30 September 2023. A 60-month target would catch more of the losses, but its newest complete year would be about 2020,
so there would be no test on recent loans. It is worth a second, smaller run as a sensitivity check.

Two limits to state in the README. The charge-off date is when SBA wrote the loan off, which comes some time after the
borrower stopped paying. And cancelled loans are left out, which a lender could not know at approval, so the score is
the risk given that the loan is disbursed.

## Proposed splits

| Split | Approval years | Loans | Charged off | Rate |
|---|---|---:|---:|---:|
| Train | 2010 to 2016 | 322,375 | 5,726 | 1.78% |
| Validation | 2017 to 2018 | 110,210 | 2,116 | 1.92% |
| COVID period, reported separately | 2019 to 2021 | 127,192 | 1,465 | 1.15% |
| Test | 2022 to 2023 | 87,605 | 2,217 | 2.53% |

Training starts in 2010 because interest rates are missing for every loan before 2009.

A 36-month outcome is only known 36 months after disbursement. For a model used from October 2021, training and
validation loans must have been disbursed by 30 September 2018. That removes 850 loans from train and 7,603 from
validation, and it is why 2019 to 2021 can't be used for training. Those years also had pandemic relief payments, so
their low rate should not be read as low risk.

The test covers only loans disbursed by 30 September 2023. About 9% of the disbursed 2023 approvals came later and are
left out, which slightly favours loans that disburse quickly.

## Columns that must not be model inputs

| Column | Why |
|---|---|
| LoanStatus, ChargeOffDate, GrossChargeOffAmount, PaidInFullDate | they are the outcome |
| TermInMonths | rewritten after a loan goes bad, see below |
| SoldSecMrktInd | set after approval; "N" appears on 111 loans from 2010 to 2019 and 84.7% of them were charged off |
| BusinessAge being empty | empty values from 2016 to 2020 have charge-off rates of 22% to 39%, so blanks may be created later |
| FirstDisbursementDate | not known at approval; used only to define the window |
| BankName and other bank columns | the bank the loan is assigned to now, not necessarily the one that approved it |
| AsOfDate, source file | describe the snapshot |

Empty BusinessAge is filled with the most common group (existing business). It must not get its own category, and merging
it with "Unanswered" would still leak a little: from 2010 to 2018, 25.43% of the 1,325 blanks were ever charged off,
against 6.84% of the 38,753 loans marked "Unanswered".

### Loan term

Loan term would normally be a strong and legitimate input, but this file doesn't hold the original term. Among loans in
the proposed population, the term is not a whole number of years for 86.1% of charged-off loans and 13.2% of
loans paid in full. Loans with whole-year terms have a 36-month charge-off rate of 0.25%, the others 8.42%. The likely
reason is that the term is shortened or changed when a loan fails. Rounding or bucketing keeps the leak, because the
changed values land in unusual buckets. The column has to go, and any published result on this data that uses term
should be read with care.

The same check on amount, guarantee share, interest rate, collateral, revolver status, jobs and franchise found
nothing similar.

## Other traps

- BusinessAge changed wording during 2018. "Existing, 5 or more years" stops and "Existing or more than 2 years old"
  starts. Both need mapping to the coarser new groups, or the model learns the year.
- The mean interest rate was 6.0% to 6.6% for 2010 to 2017 and 10.0% for 2023. The raw rate mostly reflects the
  period, so the spread over the prime rate is a better input. That needs a prime rate table.
- 277,277 paid-in-full dates fall on just two days, 31 May and 31 July 2005. They look like bulk updates, so timing of
  repayment can't be trusted for old loans.
- NAICS codes are missing for about half of the loans before 2001. This doesn't affect 2010 onwards.
- JobsSupported is self-reported and SBA doesn't check it. It is zero for up to 18.5% of loans in a year.
- A write-off recorded late could make the newest loans look safer. The 36-month rate rises steadily by disbursement
  quarter, from 1.28% in October to December 2021 to 3.29% in July to September 2023, so there is no sign of that.
- The four files cover separate approval dates, so no loan can appear in two of them. The data has no loan number.

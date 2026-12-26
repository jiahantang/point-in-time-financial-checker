# Point-in-Time Financial Statement Checker

**Was this number actually knowable on the day the model "predicted" with it?**

A runnable tool that checks financial-statement data for look-ahead leakage
before it is used to train or backtest an ML / AI model. Given statement
records (fiscal period, disclosure date, first-reported value, the value
stored in today's database, and when any revision became public), and a
prediction date chosen by the user, it flags:

- **`NOT_YET_DISCLOSED`** — the report had not been disclosed by the
  prediction date, so nothing from it could have been known.
- **`SILENT_REVISION`** — today's database value differs from the
  first-reported value and the revision only became public *after* the
  prediction date. Using today's value back then means using the future.
- **`REVISION_DATE_UNKNOWN`** — the value changed but the revision date is
  unknown, so the current value cannot be proven public on that date
  (conservative flag; the first-reported value is used instead).
- **`REVISED_BEFORE_PREDICTION_OK`** — the revision was already public, so
  the current value is legitimate point-in-time information.
- **`OK`** — disclosed in time and never revised.

It then contrasts two datasets for the same prediction date:

- **Honest (point-in-time):** only reports disclosed on or before the
  date, using the value that was public then.
- **Leaky (naive database pull):** every record at today's stored value,
  regardless of disclosure or revision timing — what a careless
  `SELECT` from a current financial database gives you.

and reports coverage, excluded records, leak flags, values that differ
from the database, earnings-surprise sign flips, and the mean signal in
each dataset.

This tool makes **no investment recommendation**, promises no returns,
and gives no personalised financial advice. It is a data-integrity check
for people building financial ML models.

## Setup and run

Requirements: **Python 3.9 or newer. No third-party dependencies**
(standard library only), so there is nothing to install.

```bash
# 1. Demo on the bundled synthetic example data (prediction date 2024-04-30)
python3 main.py

# 2. Choose your own prediction date
python3 main.py --date 2024-03-31

# 3. Interactive mode (type a date, see the report)
python3 main.py --interactive

# 4. Run on your own CSV, and also write a JSON summary
python3 main.py --csv my_data.csv --date 2024-04-30 --json report.json

# 5. Built-in self-test (hand-built cases with known answers)
python3 main.py --self-test
```

Expected demo result at `2024-04-30` (synthetic data, see below):
18 records, 15 usable honestly, 3 excluded as not yet disclosed,
4 silent-revision leak flags, 2 revision-date-unknown flags,
6 values differing from the database, 5 earnings-surprise sign flips,
mean value 99.06 (honest) vs 97.76 (leaky). Full captured output is in
`test_output.txt`; the JSON summary is in `demo_summary.json`.

## Input data format

CSV with these required columns:

| Column | Meaning |
|---|---|
| `company` | Company identifier (any string) |
| `fiscal_period_end` | End of the reporting period, `YYYY-MM-DD` |
| `disclosure_date` | Date the report was first disclosed publicly |
| `metric` | What the value measures, e.g. `net_profit` |
| `first_reported_value` | Value as first disclosed |
| `current_value` | Value stored in today's database |

Optional columns:

| Column | Meaning |
|---|---|
| `revision_date` | Date a revised value first became public (empty if never revised) |
| `expected_value` | Consensus/expected value; enables the earnings-surprise sign-flip check |

## Example data — synthetic, clearly labelled

`example_data_synthetic.csv` contains 18 **synthetic** records for
fictional companies (`SYN001`–`SYN018`), constructed by the author to
demonstrate each flag type. It is **not market data**, and the demo
output is **not a research result**: the share of flagged records in the
demo is deliberately high so every case is visible in one screen, and
says nothing about prevalence in real markets. Real prevalence and
impact numbers from the author's research are in the Evaluation section
below, with their source stated.

## Method

For each record and the chosen prediction date, the checker applies
point-in-time rules in order:

1. If `disclosure_date > prediction_date`, the record is excluded from
   the honest dataset (`NOT_YET_DISCLOSED`). A model cannot use a report
   that did not exist yet — aligning statements by fiscal period end
   instead of disclosure date is the classic way this leak enters
   backtests.
2. Else, if the value was revised (`current_value !=
   first_reported_value`):
   - revision public after the prediction date → `SILENT_REVISION`;
     the honest value is the first-reported value;
   - revision public on/before the prediction date →
     `REVISED_BEFORE_PREDICTION_OK`; the current value is legitimate;
   - revision date unknown → `REVISION_DATE_UNKNOWN`; conservatively,
     the first-reported value is used and the record is flagged for
     manual verification.
3. Else the record is `OK`.

The honest-vs-leaky contrast then quantifies, for that date, how much of
a naive database pull would have been future information: how many
records disappear, how many values change, whether earnings surprises
flip sign, and how the average signal moves. The same logic is the
preprocessing step any financial ML pipeline needs before training:
features must be built from values as they were known at prediction
time, not as databases store them today.

Design choices: zero dependencies so judges and users can run it
anywhere; conservative handling of unknown revision dates (flag, don't
assume); explicit per-record flags instead of a single score, so a user
can audit exactly which rows leak and why.

## Evaluation

Two different things are evaluated here, and they are kept separate:

**(a) The tool's logic** is verified by `python3 main.py --self-test`,
which checks hand-built cases with known answers (one per flag type,
plus summary counts and a sign-flip case) and confirms the bundled demo
runs and produces the expected flags. All checks pass; captured output
is in `test_output.txt`.

**(b) Why this matters in real data** comes from the author's own
research on Chinese A-share financial statements (*Two Leaks in Chinese
Financial Statement Data: Disclosure Timing, Silent Revisions and Return
Prediction*, manuscript under review; numbers below are from that
study, not from this tool's synthetic demo):

- Sample: **381,276 stock-months, 2010–2024**, with six prespecified
  alignment schemes and four prediction models.
- **Leaky alignment** (statements aligned as if available before
  disclosure / at today's values): out-of-sample **R² = 0.409%**,
  long–short return **4.433%/month**.
- **Strict point-in-time alignment** (only values disclosed by the
  prediction date, as first reported): **R² = −0.094%**,
  long–short return **2.70%/month**.
  In other words, the apparent predictive power largely disappears once
  the model is restricted to information that actually existed at
  prediction time — the leaky baseline is the flattering one, and it is
  wrong.
- **Silent revisions are common:** of **11,979** first-filed annual
  reports, **15.2%** (95% CI 14.6–15.8%) had at least one key figure
  later rewritten in databases, about **four-fifths** of them through
  the comparative columns of the following year's report rather than a
  visible correction announcement.
- Among revised firm-years, **17%** had the sign of the earnings
  surprise reversed by the revision — a "beat" becomes a "miss" or vice
  versa if today's value is used in place of the first-reported one.

Baseline comparison, stated plainly: the baseline a practitioner
usually (implicitly) uses is the naive current-database pull. On real
data that baseline overstates R² from −0.094% to +0.409% and the
long–short return from 2.70% to 4.433%/month. This tool exists to catch
exactly that gap before a model is trained, not after a backtest has
been believed.

Assumptions behind those numbers: A-share listed companies, annual
reports, the study's prespecified alignment schemes and models; they
describe that market and period and should not be extrapolated to other
markets without re-measurement. The manuscript is under peer review and
the numbers may be revised in that process.

## Limitations and risks

- **The checker is only as good as its inputs.** It needs disclosure
  dates, first-reported values, and revision dates. Many commercial
  databases do not retain first-reported values or revision timestamps;
  where `revision_date` is missing the tool flags conservatively rather
  than guessing, but it cannot recover information the source discarded.
- **It checks timing, not truth.** A value disclosed on time can still
  be wrong, manipulated, or later restated for fraud; point-in-time
  correctness is necessary, not sufficient, for a trustworthy dataset.
- **One metric, one date at a time.** The demo schema carries a single
  value per record; real pipelines must apply the same check per field,
  per statement, and per prediction date, including intra-year reports
  and non-financial disclosures.
- **Survivorship and coverage leaks are out of scope.** Delisted
  companies missing from today's database, index-membership changes, and
  other selection effects are separate leakage channels this tool does
  not detect.
- **Synthetic demo ≠ evidence.** The bundled example is constructed to
  show the mechanism. Anyone citing impact should cite the real-study
  numbers above with their source and caveats, not the demo output.
- **What users should verify before trusting a backtest:** that every
  feature's value and timestamp were public before the prediction time;
  how the data vendor handles restatements; whether alignment uses
  disclosure dates rather than period-end dates; and whether results
  survive a strict point-in-time rebuild like the honest dataset here.
- **No financial advice.** Nothing here recommends buying, selling, or
  holding any security, and no return is promised or implied.

## Attribution

- Code and synthetic example data: written by the author for this
  project; Python standard library only, no third-party code, models,
  or datasets.
- Real-data evaluation numbers: from the author's manuscript *Two Leaks
  in Chinese Financial Statement Data: Disclosure Timing, Silent
  Revisions and Return Prediction* (under review), as cited in the
  Evaluation section. No proprietary database content is included in
  this repository.
- Built for the Devpost competition *AI in Finance: Investing &
  Financial Decisions*. AI assistance was used in preparing this
  submission package; the research design, data work, and numbers are
  the author's, and the author takes responsibility for the content.

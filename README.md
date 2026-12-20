# Tabular Data Contract Validator

[![CI](https://github.com/MHKhan50/tabular-data-contract-validator/actions/workflows/ci.yml/badge.svg)](https://github.com/MHKhan50/tabular-data-contract-validator/actions/workflows/ci.yml)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128623.svg)](https://doi.org/10.5281/zenodo.25128623)

**Which pipeline faults does a simple data contract catch, and which ones actually hurt the model?**

Version `0.1.0` · Python 3.9+ · numpy, pandas, scikit-learn, scipy · CPU, about a minute

A model trained on one hospital's table is often scored on tables exported by another system, another site or a
later version of the same pipeline. Units change, codes shift by one, "not measured" becomes 0, columns get swapped.
A *data contract* records what the development table looked like and checks every new table against it before the
model sees it. This project builds a small, dependency-light contract validator and measures it on real data:
how often it raises false alarms, which realistic faults it catches, and whether the faults it catches are the ones
that hurt the model.

## The contract
Learned from a development table (`tabcontract.contract.infer`), stored as JSON, and checked with `validate`:

| Check | Fails when | Threshold |
|---|---|---|
| schema | a contracted column is missing, or an unknown column appears | any |
| type | a value is not numeric | any |
| missing | the missing share rises by more than | 10 points |
| range | values fall outside the development min/max widened by 10% of the range | more than 2% |
| category | values fall in a category never seen in development | more than 2% |
| PSI | the population stability index exceeds 0.25 **and** its sampling critical value (chi-square approximation, α = 0.01, Bonferroni over columns) | see left |
| duplicates | the share of exact duplicate rows rises by more than | 5 points |
| prevalence | the label rate moves by more than (only when labels are present) | 15 points |

All thresholds were fixed before the real data was run. The PSI critical value matters on small tables: with ~90 test
rows, the plain 0.25 rule raised a false alarm on most clean test splits in a synthetic dry run.

## Data
**UCI Heart Disease** (Janosi, Steinbrunn, Pfisterer and Detrano, 1988; UCI Machine Learning Repository,
doi:10.24432/C52P4X; CC BY 4.0): four hospitals (Cleveland, Hungary, Switzerland, VA Long Beach), 13 attributes and
a binary target (disease present). Downloaded from UCI on first use and cached in `~/.cache/tabcontract`; not
committed. Cholesterol or blood pressure of 0 is treated as missing, as documented for the Switzerland and VA files.

## Experiments
**A. Pipeline faults.** 50 random stratified 70/30 splits of the Cleveland data. A contract and a logistic-regression
model (10 attributes: slope, ca and thal are mostly missing at the other sites) are fitted on the 70%. The 30% is
checked clean (false alarms) and after each of ten faults:

| Fault | What it simulates |
|---|---|
| chol in mmol/L | a site reports cholesterol in mmol/L instead of mg/dL |
| missing written as 0 | "not measured" exported as 0 for 25% of cholesterol and blood pressure |
| 25% heart rate missing | an export drops a quarter of maximum heart rate values |
| chest pain coded 0-3 | chest-pain type shifted by one |
| sex coded 1/2 | sex coded 1/2 instead of 0/1 |
| BP and heart rate swapped | two numeric columns swapped |
| ST depression x10 | ST depression stored in tenths of a millimetre |
| exercise angina flipped | yes/no meaning reversed |
| older case mix | a real population shift: patients aged 55+ oversampled four-fold |
| 30% duplicated rows | rows exported twice |

A fault counts as **harmful** if it raises the model's median Brier score by 0.02 or more (fixed in advance).

**B. Other hospitals.** Contract and model fitted on all Cleveland rows, then the three other hospitals are checked
and scored.

## Results

![Detection](results/detection.svg)

**A. Pipeline faults** (50 Cleveland test splits of about 91 rows; full table in `results/summary.md`)

| Fault | Flagged | Median ΔBrier | Median ΔAUROC | Harmful |
|---|---|---|---|---|
| clean (false alarms) | **26%** | 0.000 | 0.000 | no |
| ST depression x10 | 100% | +0.132 | −0.060 | yes |
| chest pain coded 0-3 | 100% | +0.047 | −0.060 | yes |
| BP and heart rate swapped | 100% | +0.046 | −0.059 | yes |
| sex coded 1/2 | 100% | +0.036 | −0.067 | yes |
| chol in mmol/L | 100% | +0.030 | −0.000 | yes |
| missing written as 0 | 100% | +0.028 | −0.036 | yes |
| exercise angina flipped | 100% | +0.017 | −0.025 | no |
| older case mix | 100% | +0.017 | −0.025 | no |
| 30% duplicated rows | 100% | +0.003 | −0.004 | no |
| 25% heart rate missing | 100% | +0.002 | −0.004 | no |

**B. Other hospitals** (contract and model from all 303 Cleveland rows)

| Site | Failed checks | AUROC | Brier |
|---|---|---|---|
| Hungary | 10 | 0.878 | 0.133 |
| Switzerland | 15 | 0.752 | 0.159 |
| VA Long Beach | 17 | 0.738 | 0.173 |

What this shows:
1. **Every fault was caught, including all six harmful ones**, in all 50 splits. Unit errors, shifted codes, swapped
   columns and zero-coded missing values are easy for a contract and costly for the model.
2. **The contract cannot tell harmful from harmless.** Four faults that barely moved the Brier score were flagged
   just as often. A failed check means "look at this table", not "the model will be wrong".
3. **False alarms are the real cost on small tables.** With the thresholds fixed in advance, 26% of clean ~91-row
   splits were flagged. Nine of the 13 flagged splits failed a range check: two out-of-range rows are already more
   than 2% of such a table. Small tables need count-based or interval-based limits.
4. **Failed checks do not rank hospitals by model quality.** Hungary failed 10 checks and the model still scored
   AUROC 0.878 there, the best of the three hospitals. Most failures come from columns that the model does
   not use (slope, ca, thal are mostly missing) or from case-mix differences.

## Limitations
- One dataset with small tables. The faults are simulated, applied one at a time and at a fixed strength.
- "Harmful" is defined by one model (logistic regression on ten attributes) and one threshold (Brier +0.02).
- The thresholds were not tuned. Tuning them on these splits would lower the false-alarm rate but would also
  overfit this data.

## Run
```bash
bash scripts/run_heart.sh          # tests, then both experiments; writes results/
```
Outputs: `results/summary.md`, `summary.json`, `corruption_summary.csv`, `corruption_runs.csv`, `cross_site.csv`,
`contract_cleveland.json` (the learned contract: summary statistics only) and `detection.svg`.

Use on your own table:
```python
from tabcontract import contract as C

con = C.infer(dev_df, numeric=[...], categorical=[...], target="label")
problems = C.failed(C.validate(con, new_df))
```

## Licence and citation
Code: MIT. See `CITATION.cff`. The UCI data keeps its own licence (CC BY 4.0).

## Development

```bash
make install   # dependencies
make test      # unit tests
make lint      # ruff lint and format check
make run       # tabcontract --help
make docker    # build the image and run the CLI
```

Every push runs lint and tests on Python 3.10 and 3.12 (GitHub Actions).

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).

# Tabular Data Contract Validator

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
To be filled after the run.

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

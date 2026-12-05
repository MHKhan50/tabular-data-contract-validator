## A. Pipeline faults on Cleveland test splits (50 repeats)

| Fault | Flagged | Median change in Brier | Median change in AUROC | Harmful | Checks that fired most |
|---|---|---|---|---|---|
| clean | 26% | +0.000 | +0.000 | no | range, psi |
| chol in mmol/L | 100% | +0.030 | -0.000 | yes | range, psi |
| missing written as 0 | 100% | +0.028 | -0.036 | yes | range, psi |
| 25% heart rate missing | 100% | +0.002 | -0.004 | no | missing, range, psi |
| chest pain coded 0-3 | 100% | +0.047 | -0.060 | yes | psi, category, range |
| sex coded 1/2 | 100% | +0.036 | -0.067 | yes | psi, category, range |
| BP and heart rate swapped | 100% | +0.046 | -0.059 | yes | psi, range |
| ST depression x10 | 100% | +0.132 | -0.060 | yes | range, psi |
| exercise angina flipped | 100% | +0.017 | -0.025 | no | psi, range |
| older case mix | 100% | +0.017 | -0.025 | no | psi, duplicates, range |
| 30% duplicated rows | 100% | +0.003 | -0.004 | no | duplicates, psi, range |

## B. Contract and model from Cleveland, checked on the other hospitals

| Site | Rows | Failed checks | missing | range | category | PSI | prevalence | AUROC | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Hungary | 294 | 10 | 3 | 0 | 0 | 7 | 0 | 0.878 | 0.133 |
| Switzerland | 123 | 15 | 5 | 1 | 0 | 8 | 1 | 0.752 | 0.159 |
| VA Long Beach | 200 | 17 | 8 | 0 | 0 | 8 | 1 | 0.738 | 0.173 |

Failed checks per site:

- **Hungary**: age:psi; trestbps:psi; thalach:psi; oldpeak:psi; restecg:psi; slope:missing; slope:psi; ca:missing; thal:missing; thal:psi
- **Switzerland**: trestbps:psi; chol:missing; thalach:psi; oldpeak:range; oldpeak:psi; sex:psi; cp:psi; fbs:missing; restecg:psi; slope:missing; ca:missing; ca:psi; thal:missing; thal:psi; target:prevalence
- **VA Long Beach**: age:psi; trestbps:missing; chol:missing; thalach:missing; thalach:psi; oldpeak:missing; oldpeak:psi; sex:psi; restecg:psi; exang:missing; exang:psi; slope:missing; slope:psi; ca:missing; thal:missing; thal:psi; target:prevalence

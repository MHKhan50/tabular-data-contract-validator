"""A data contract: what a development table looked like, and checks that a new table still matches it.

Thresholds are fixed constants, chosen before any cross-site data was examined.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

MISSING_TOL = 0.10  # missing share may rise by at most 10 percentage points
RANGE_TOL = 0.02  # at most 2% of values outside the plausible range
RANGE_PAD = 0.10  # plausible range = development min/max widened by 10% of the development range per side
CATEGORY_TOL = 0.02  # at most 2% of values in an unseen category
PSI_FAIL = 0.25  # population stability index above this fails ...
PSI_ALPHA = 0.01  # ... and only if it is also above its sampling critical value at this level (Bonferroni over columns)
DUPLICATE_TOL = 0.05  # exact duplicate rows may rise by at most 5 percentage points
PREVALENCE_TOL = 0.15  # label prevalence may move by at most 15 points (only when labels exist)
N_BINS = 10


@dataclass
class Check:
    column: str
    check: str
    value: float
    threshold: float
    passed: bool


def _psi(ref: np.ndarray, cur: np.ndarray) -> float:
    eps = 1e-4
    ref = np.clip(ref, eps, None)
    cur = np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def infer(df: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str], target: Optional[str] = None) -> Dict:
    """Learn a contract from a development table."""
    cols = {}
    for c in numeric:
        x = df[c].dropna().to_numpy(float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)[1:-1])) if len(x) else np.array([])
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
        cols[c] = {
            "kind": "numeric",
            "missing": float(df[c].isna().mean()),
            "min": float(x.min()) if len(x) else None,
            "max": float(x.max()) if len(x) else None,
            "edges": edges.tolist(),
            "ref": (counts / max(counts.sum(), 1)).tolist(),
        }
    for c in categorical:
        vc = df[c].dropna().value_counts(normalize=True).sort_index()
        cols[c] = {
            "kind": "categorical",
            "missing": float(df[c].isna().mean()),
            "levels": [float(v) for v in vc.index],
            "ref": vc.tolist(),
        }
    feats = list(numeric) + list(categorical)
    out = {"version": 1, "n_rows": int(len(df)), "columns": cols, "duplicates": float(df[feats].duplicated().mean())}
    if target is not None:
        out["target"] = {"name": target, "prevalence": float(df[target].mean())}
    return out


def psi_limit(n_ref: int, n_cur: int, n_bins: int, n_tests: int) -> float:
    """PSI threshold: the fixed 0.25 rule, raised to the PSI's sampling critical value for small tables.

    Under no shift, PSI is approximately (1/n_ref + 1/n_cur) * chi-square with (bins - 1) degrees of freedom.
    """
    crit = (1 / max(n_ref, 1) + 1 / max(n_cur, 1)) * chi2.ppf(1 - PSI_ALPHA / max(n_tests, 1), max(n_bins - 1, 1))
    return float(max(PSI_FAIL, crit))


def validate(contract: Dict, df: pd.DataFrame) -> List[Check]:
    """Run every check; a column that is absent fails the schema check and is skipped otherwise."""
    res: List[Check] = []
    n_ref, n_tests = contract["n_rows"], len(contract["columns"])
    for c, spec in contract["columns"].items():
        if c not in df.columns:
            res.append(Check(c, "schema", 1.0, 0.0, False))
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        nonnum = float((s.isna() & df[c].notna()).mean())
        res.append(Check(c, "type", nonnum, 0.0, nonnum == 0.0))
        miss = float(s.isna().mean())
        res.append(Check(c, "missing", miss - spec["missing"], MISSING_TOL, miss - spec["missing"] <= MISSING_TOL))
        x = s.dropna().to_numpy(float)
        if len(x) == 0:
            continue
        if spec["kind"] == "numeric":
            pad = RANGE_PAD * (spec["max"] - spec["min"])
            out = float(((x < spec["min"] - pad) | (x > spec["max"] + pad)).mean())
            res.append(Check(c, "range", out, RANGE_TOL, out <= RANGE_TOL))
            edges = np.asarray(spec["edges"])
            counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
            psi = _psi(np.asarray(spec["ref"]), counts / counts.sum())
            nb = len(edges) + 1
        else:
            levels = spec["levels"]
            unseen = float((~np.isin(x, levels)).mean())
            res.append(Check(c, "category", unseen, CATEGORY_TOL, unseen <= CATEGORY_TOL))
            cur = np.array([(x == v).mean() for v in levels])
            psi = _psi(np.asarray(spec["ref"]), cur)
            nb = len(levels)
        lim = psi_limit(n_ref, len(x), nb, n_tests)
        res.append(Check(c, "psi", psi, lim, psi <= lim))
    extra = [
        c
        for c in df.columns
        if c not in contract["columns"] and c not in ("site", contract.get("target", {}).get("name"))
    ]
    for c in extra:
        res.append(Check(c, "schema", 1.0, 0.0, False))
    feats = [c for c in contract["columns"] if c in df.columns]
    dup = float(df[feats].duplicated().mean()) - contract.get("duplicates", 0.0)
    res.append(Check("(all)", "duplicates", dup, DUPLICATE_TOL, dup <= DUPLICATE_TOL))
    t = contract.get("target")
    if t and t["name"] in df.columns:
        d = abs(float(df[t["name"]].mean()) - t["prevalence"])
        res.append(Check(t["name"], "prevalence", d, PREVALENCE_TOL, d <= PREVALENCE_TOL))
    return res


def failed(checks: List[Check]) -> List[Check]:
    return [c for c in checks if not c.passed]


def save(contract: Dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(contract, f, indent=1)


def to_frame(checks: List[Check]) -> pd.DataFrame:
    return pd.DataFrame([asdict(c) for c in checks])

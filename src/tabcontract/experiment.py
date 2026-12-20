"""Two experiments on the UCI Heart Disease data.

A. Corruption matrix: 50 random 70/30 splits of the Cleveland data. A contract and a model are fitted on the 70%;
   the 30% is checked clean (false alarms) and after each of ten pipeline faults (detection), and the model's
   Brier score and AUROC are compared with the clean split (harm).
B. Cross-site: contract and model fitted on all Cleveland rows, then the three other hospitals are checked.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import contract as C
from .corrupt import CORRUPTIONS
from .data import CATEGORICAL, FEATURES, NUMERIC
from .model import make_model, scores

HARM_BRIER = 0.02  # a fault is harmful if it raises the Brier score by at least this much (fixed in advance)


def corruption_matrix(dev: pd.DataFrame, repeats: int = 50, seed: int = 2026) -> pd.DataFrame:
    rows: List[Dict] = []
    for r in range(repeats):
        tr, te = train_test_split(dev, test_size=0.3, stratify=dev["target"], random_state=seed + r)
        con = C.infer(tr, NUMERIC, CATEGORICAL, target="target")
        model = make_model().fit(tr[FEATURES], tr["target"])
        base = scores(te["target"], model.predict_proba(te[FEATURES])[:, 1])
        cases = {"clean": te.reset_index(drop=True)}
        rng = np.random.default_rng(seed * 1000 + r)
        for name, fn in CORRUPTIONS.items():
            cases[name] = fn(te.reset_index(drop=True), rng)
        for name, d in cases.items():
            fails = C.failed(C.validate(con, d))
            s = scores(d["target"], model.predict_proba(d[FEATURES])[:, 1])
            rows.append(
                {
                    "repeat": r,
                    "case": name,
                    "flagged": bool(fails),
                    "failed_checks": ";".join(sorted({f"{f.column}:{f.check}" for f in fails})),
                    "d_brier": s["brier"] - base["brier"],
                    "d_auroc": s["auroc"] - base["auroc"],
                }
            )
    return pd.DataFrame(rows)


def summarise_matrix(m: pd.DataFrame) -> pd.DataFrame:
    out = []
    for case, g in m.groupby("case", sort=False):
        kinds = Counter(k.split(":")[1] for fc in g["failed_checks"] if fc for k in fc.split(";"))
        out.append(
            {
                "case": case,
                "flag_rate": g["flagged"].mean(),
                "median_d_brier": g["d_brier"].median(),
                "median_d_auroc": g["d_auroc"].median(),
                "harmful": bool(g["d_brier"].median() >= HARM_BRIER),
                "main_checks": ", ".join(k for k, _ in kinds.most_common(3)),
            }
        )
    return pd.DataFrame(out)


def cross_site(df: pd.DataFrame) -> pd.DataFrame:
    dev = df[df.site == "Cleveland"]
    con = C.infer(dev, NUMERIC, CATEGORICAL, target="target")
    model = make_model().fit(dev[FEATURES], dev["target"])
    rows = []
    for site, d in df.groupby("site", sort=False):
        if site == "Cleveland":
            continue
        fails = C.failed(C.validate(con, d))
        s = scores(d["target"], model.predict_proba(d[FEATURES])[:, 1])
        by = Counter(f.check for f in fails)
        rows.append(
            {
                "site": site,
                "n": len(d),
                "failed_checks": len(fails),
                "missing": by.get("missing", 0),
                "range": by.get("range", 0),
                "category": by.get("category", 0),
                "psi": by.get("psi", 0),
                "prevalence": by.get("prevalence", 0),
                "failed": "; ".join(f"{f.column}:{f.check}" for f in fails),
                "auroc": s["auroc"],
                "brier": s["brier"],
            }
        )
    return pd.DataFrame(rows), con


def svg(summary: pd.DataFrame, path: str) -> None:
    s = summary[summary.case != "clean"].sort_values("flag_rate")
    clean = float(summary.loc[summary.case == "clean", "flag_rate"].iloc[0])
    W, row, L, T = 860, 30, 250, 70
    H = T + row * len(s) + 50
    x = lambda v: L + v * (W - L - 90)
    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'font-family="Helvetica, Arial, sans-serif" font-size="13">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="{L}" y="24" font-size="15" font-weight="bold" fill="#1a1a1a">Share of 50 test splits the contract flagged</text>',
        f'<rect x="{L}" y="36" width="12" height="12" rx="2" fill="#C8102E"/><text x="{L + 18}" y="47" fill="#333">harmful fault (Brier +{HARM_BRIER} or more)</text>',
        f'<rect x="{L + 250}" y="36" width="12" height="12" rx="2" fill="#1F4E9C"/><text x="{L + 268}" y="47" fill="#333">harmless to the model</text>',
    ]
    for v in (0, 0.25, 0.5, 0.75, 1):
        o.append(
            f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T - 6}" y2="{T + row * len(s)}" stroke="#e5e5e5"/>'
            f'<text x="{x(v):.1f}" y="{T + row * len(s) + 18}" text-anchor="middle" fill="#666">{int(v * 100)}%</text>'
        )
    for i, r in enumerate(s.itertuples()):
        y = T + i * row
        col = "#C8102E" if r.harmful else "#1F4E9C"
        w = max(x(r.flag_rate) - L, 0)
        o.append(
            f'<text x="{L - 10}" y="{y + 18}" text-anchor="end" fill="#1a1a1a">{r.case}</text>'
            f'<rect x="{L}" y="{y + 5}" width="{w:.1f}" height="{row - 10}" rx="3" fill="{col}"/>'
            f'<text x="{L + w + 6:.1f}" y="{y + 19}" fill="#333">{r.flag_rate * 100:.0f}%</text>'
        )
    o.append(
        f'<line x1="{x(clean):.1f}" x2="{x(clean):.1f}" y1="{T - 6}" y2="{T + row * len(s)}" stroke="#E3A800" stroke-width="2" stroke-dasharray="5 4"/>'
        f'<text x="{x(clean) + 4:.1f}" y="{T - 10}" fill="#9a7400" font-size="12">clean splits flagged: {clean * 100:.0f}%</text>'
    )
    o.append(
        f'<text x="{L}" y="{H - 8}" fill="#666" font-size="12">Contract and model fitted on 70% of the Cleveland data; faults applied to the other 30%.</text></svg>'
    )
    Path(path).write_text("\n".join(o))


def run(df: pd.DataFrame, out: str, repeats: int = 50) -> Dict:
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    m = corruption_matrix(df[df.site == "Cleveland"].reset_index(drop=True), repeats)
    summ = summarise_matrix(m)
    sites, con = cross_site(df)
    m.to_csv(o / "corruption_runs.csv", index=False)
    summ.to_csv(o / "corruption_summary.csv", index=False)
    sites.to_csv(o / "cross_site.csv", index=False)
    C.save(con, str(o / "contract_cleveland.json"))
    svg(summ, str(o / "detection.svg"))
    res = {
        "repeats": repeats,
        "harm_brier": HARM_BRIER,
        "corruptions": summ.to_dict("records"),
        "cross_site": sites.drop(columns="failed").to_dict("records"),
    }
    (o / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    (o / "summary.md").write_text(markdown(summ, sites, repeats))
    return res


def markdown(summ: pd.DataFrame, sites: pd.DataFrame, repeats: int) -> str:
    L = [
        f"## A. Pipeline faults on Cleveland test splits ({repeats} repeats)",
        "",
        "| Fault | Flagged | Median change in Brier | Median change in AUROC | Harmful | Checks that fired most |",
        "|---|---|---|---|---|---|",
    ]
    for r in summ.itertuples():
        L.append(
            f"| {r.case} | {r.flag_rate * 100:.0f}% | {r.median_d_brier:+.3f} | {r.median_d_auroc:+.3f} | "
            f"{'yes' if r.harmful else 'no'} | {r.main_checks or '-'} |"
        )
    L += [
        "",
        "## B. Contract and model from Cleveland, checked on the other hospitals",
        "",
        "| Site | Rows | Failed checks | missing | range | category | PSI | prevalence | AUROC | Brier |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sites.itertuples():
        L.append(
            f"| {r.site} | {r.n} | {r.failed_checks} | {r.missing} | {r.range} | {r.category} | {r.psi} | "
            f"{r.prevalence} | {r.auroc:.3f} | {r.brier:.3f} |"
        )
    L += ["", "Failed checks per site:", ""] + [f"- **{r.site}**: {r.failed}" for r in sites.itertuples()]
    return "\n".join(L) + "\n"

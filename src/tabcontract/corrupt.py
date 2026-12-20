"""Realistic pipeline faults applied to a clean table. Each returns a new DataFrame."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd


def chol_mmol(df, rng):  # a site reports cholesterol in mmol/L instead of mg/dL
    d = df.copy()
    d["chol"] = (d["chol"] / 38.67).round(2)
    return d


def missing_as_zero(df, rng):  # "not measured" written as 0
    d = df.copy()
    for c in ("chol", "trestbps"):
        m = rng.random(len(d)) < 0.25
        d.loc[m, c] = 0.0
    return d


def missing_spike(df, rng):  # an export drops a quarter of the heart-rate values
    d = df.copy()
    d.loc[rng.random(len(d)) < 0.25, "thalach"] = np.nan
    return d


def cp_zero_based(df, rng):  # chest-pain type coded 0-3 instead of 1-4
    d = df.copy()
    d["cp"] = d["cp"] - 1
    return d


def sex_one_two(df, rng):  # sex coded 1/2 instead of 0/1
    d = df.copy()
    d["sex"] = d["sex"] + 1
    return d


def column_swap(df, rng):  # resting blood pressure and maximum heart rate swapped
    d = df.copy()
    d["trestbps"], d["thalach"] = df["thalach"].values, df["trestbps"].values
    return d


def oldpeak_x10(df, rng):  # ST depression stored in tenths of a millimetre
    d = df.copy()
    d["oldpeak"] = d["oldpeak"] * 10
    return d


def older_population(df, rng):  # a genuine case-mix shift: patients aged 55 and over oversampled
    w = np.where(df["age"] >= 55, 4.0, 1.0)
    idx = rng.choice(len(df), size=len(df), replace=True, p=w / w.sum())
    return df.iloc[idx].reset_index(drop=True)


def exang_flipped(df, rng):  # yes/no meaning reversed for exercise angina
    d = df.copy()
    d["exang"] = 1 - d["exang"]
    return d


def row_duplicates(df, rng):  # the same 30% of rows exported twice
    extra = df.sample(frac=0.3, random_state=int(rng.integers(1 << 30)))
    return pd.concat([df, extra], ignore_index=True)


CORRUPTIONS: Dict[str, Callable] = {
    "chol in mmol/L": chol_mmol,
    "missing written as 0": missing_as_zero,
    "25% heart rate missing": missing_spike,
    "chest pain coded 0-3": cp_zero_based,
    "sex coded 1/2": sex_one_two,
    "BP and heart rate swapped": column_swap,
    "ST depression x10": oldpeak_x10,
    "exercise angina flipped": exang_flipped,
    "older case mix": older_population,
    "30% duplicated rows": row_duplicates,
}

"""UCI Heart Disease: four hospitals, the 13 usual attributes, a binary target.

The files are downloaded from the UCI repository on first use and cached; nothing is committed.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]
SITES = {"cleveland": "Cleveland", "hungarian": "Hungary", "switzerland": "Switzerland", "va": "VA Long Beach"}
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERIC + CATEGORICAL
# slope, ca and thal are mostly missing outside Cleveland, so the model uses the other ten
MODEL_NUMERIC = NUMERIC
MODEL_CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang"]

UCI_DIR = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
CACHE = Path(os.environ.get("TABCONTRACT_CACHE", Path.home() / ".cache" / "tabcontract"))


def _parse(raw: bytes, site: str) -> pd.DataFrame:
    df = pd.read_csv(
        io.StringIO(raw.decode("latin-1")),
        header=None,
        names=COLUMNS,
        na_values=["?", "-9", "-9.0"],
        skipinitialspace=True,
    )
    df = df.apply(pd.to_numeric, errors="coerce")
    df["site"] = site
    return df


def _fetch() -> Dict[str, bytes]:
    try:
        return {s: urllib.request.urlopen(f"{UCI_DIR}processed.{s}.data", timeout=60).read() for s in SITES}
    except Exception:
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(UCI_ZIP, timeout=120).read()))
        return {s: z.read(next(n for n in z.namelist() if n.endswith(f"processed.{s}.data"))) for s in SITES}


def load_heart(folder: Optional[str] = None) -> pd.DataFrame:
    """Return one DataFrame with a `site` column and a binary `target` (num > 0)."""
    root = Path(folder) if folder else CACHE
    paths = {s: root / f"processed.{s}.data" for s in SITES}
    if not all(p.exists() for p in paths.values()):
        if folder:
            raise FileNotFoundError(f"processed.*.data for all four sites not found in {folder}")
        root.mkdir(parents=True, exist_ok=True)
        for s, raw in _fetch().items():
            paths[s].write_bytes(raw)
    df = pd.concat([_parse(paths[s].read_bytes(), SITES[s]) for s in SITES], ignore_index=True)
    for col in ("chol", "trestbps"):  # 0 means "not measured" in the Switzerland and VA files
        df.loc[df[col] == 0, col] = np.nan
    df["target"] = (df["num"] > 0).astype(int)
    return df.drop(columns="num")

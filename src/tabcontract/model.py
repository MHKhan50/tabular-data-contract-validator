from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import MODEL_CATEGORICAL, MODEL_NUMERIC


def make_model():
    pre = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), MODEL_NUMERIC),
            (
                "cat",
                make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
                MODEL_CATEGORICAL,
            ),
        ]
    )
    return make_pipeline(pre, LogisticRegression(max_iter=2000))


def scores(y, p) -> dict:
    y = np.asarray(y)
    auc = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")
    return {"auroc": auc, "brier": float(brier_score_loss(y, p))}

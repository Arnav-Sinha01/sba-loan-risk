"""The two models, and the calibration step they share."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, FEATURES, NUMERIC


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_logistic(df: pd.DataFrame, c: float = 1.0):
    encode = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=500), CATEGORICAL),
        ]
    )
    return make_pipeline(encode, LogisticRegression(C=c, max_iter=1000)).fit(df[FEATURES], df.charged_off)


@dataclass
class Boosted:
    """LightGBM with its category levels fixed at training time. A level it never saw is treated as missing."""

    booster: lgb.Booster
    levels: dict[str, list[str]]

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        return encode(df, self.levels)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self.booster.predict(self.encode(df), num_iteration=self.booster.best_iteration)
        return np.column_stack([1 - p, p])


def encode(df: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    x = df[FEATURES].copy()
    for c in CATEGORICAL:
        x[c] = pd.Categorical(x[c].where(x[c].isin(levels[c])), categories=levels[c])
    return x


def fit_boosted(train: pd.DataFrame, stop: pd.DataFrame, leaves: int, min_child: int, threads: int = 2) -> Boosted:
    """`stop` decides the number of trees, so it must be later in time than `train` and not used to report results."""
    levels = {c: sorted(train[c].dropna().unique()) for c in CATEGORICAL}
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": leaves,
        "min_data_in_leaf": min_child,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "cat_smooth": 50,
        "min_data_per_group": 200,
        "max_bin": 127,
        "num_threads": threads,
        "seed": 7,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    data = lgb.Dataset(encode(train, levels), train.charged_off)
    check = lgb.Dataset(encode(stop, levels), stop.charged_off, reference=data)
    booster = lgb.train(params, data, 1500, valid_sets=[check], callbacks=[lgb.early_stopping(75, verbose=False)])
    return Boosted(booster, levels)


@dataclass
class Calibrated:
    """Rescales a model's log-odds with one slope and one intercept. The ranking of loans doesn't change."""

    model: object
    slope: float
    intercept: float

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        z = logit(self.model.predict_proba(df[FEATURES])[:, 1])
        return 1 / (1 + np.exp(-(self.slope * z + self.intercept)))


def calibrate(model, df: pd.DataFrame) -> Calibrated:
    z = logit(model.predict_proba(df[FEATURES])[:, 1]).reshape(-1, 1)
    fit = LogisticRegression(C=1e6).fit(z, df.charged_off)
    return Calibrated(model, float(fit.coef_[0, 0]), float(fit.intercept_[0]))

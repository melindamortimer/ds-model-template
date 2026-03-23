"""sklearn-compatible feature preprocessor with fit-time state storage."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class BasePreprocessor(BaseEstimator, TransformerMixin):
    """Configurable preprocessor for tabular ML pipelines.

    Users configure by setting class-level feature group constants.
    The ``fit`` / ``transform`` pattern ensures consistent preprocessing
    between training and inference.

    Class-level configuration (override for your project)::

        NUMERIC_FEATURES      — numeric columns to keep as-is
        CATEGORICAL_FEATURES  — columns to one-hot encode (drop-first)
        LOG_FEATURES          — columns to ``log1p``-transform
        IMPUTE_WITH_ZERO      — columns where NULL means 0
        IMPUTE_WITH_MEDIAN    — columns to impute with training median
        BINARY_INDICATOR_RULES — dict mapping new column name → callable
            that takes a DataFrame and returns a boolean Series
    """

    # ----- TODO: REPLACE — Define your feature groups -----
    NUMERIC_FEATURES: list[str] = ["feature_1", "feature_2"]
    CATEGORICAL_FEATURES: list[str] = ["category_col"]
    LOG_FEATURES: list[str] = ["skewed_feature"]
    IMPUTE_WITH_ZERO: list[str] = ["sparse_feature"]
    IMPUTE_WITH_MEDIAN: list[str] = ["feature_with_nulls"]
    BINARY_INDICATOR_RULES: dict[str, Callable] = {
        "has_data": lambda df: df["sparse_feature"].notna(),
    }
    # ----- END TODO -----

    def fit(self, X: pd.DataFrame, y=None) -> "BasePreprocessor":
        """Learn imputation medians and category sets from training data."""
        self.medians_ = {
            col: float(X[col].median()) for col in self.IMPUTE_WITH_MEDIAN
        }
        if self.CATEGORICAL_FEATURES:
            self.categories_ = {
                col: sorted(X[col].dropna().unique())
                for col in self.CATEGORICAL_FEATURES
            }
        else:
            self.categories_ = {}

        # Pre-compute output feature names
        numeric = (
            self.NUMERIC_FEATURES
            + [c for c in self.IMPUTE_WITH_ZERO if c not in self.NUMERIC_FEATURES]
            + self.LOG_FEATURES
        )
        indicators = list(self.BINARY_INDICATOR_RULES.keys())
        cat_dummies = []
        for col, cats in self.categories_.items():
            cat_dummies += [f"{col}_{c}" for c in cats[1:]]  # drop first
        self.feature_names_ = numeric + indicators + cat_dummies
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Apply indicators, imputation, log-transform, and one-hot encoding."""
        out = X.copy()

        # Binary indicators (before imputation destroys null signal)
        for name, rule in self.BINARY_INDICATOR_RULES.items():
            out[name] = rule(out).astype(float)

        # Impute with zero
        for col in self.IMPUTE_WITH_ZERO:
            out[col] = out[col].fillna(0)

        # Impute with stored training medians
        for col, med in self.medians_.items():
            out[col] = out[col].fillna(med)

        # Log-transform skewed features
        for col in self.LOG_FEATURES:
            out[col] = np.log1p(out[col].astype(float))

        # One-hot encode categoricals (drop first)
        for col, cats in self.categories_.items():
            for cat in cats[1:]:
                out[f"{col}_{cat}"] = (out[col] == cat).astype(float)

        return out[self.feature_names_].values

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Return post-transform feature names for downstream use."""
        return self.feature_names_

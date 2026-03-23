"""SHAP-based model interpretability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


def compute_shap_values(
    model,
    X: pd.DataFrame | np.ndarray,
    feature_names: list[str] | None = None,
) -> shap.Explanation:
    """Compute SHAP values using the unified ``shap.Explainer`` API.

    ``shap.Explainer`` auto-selects the appropriate algorithm:
    ``TreeExplainer`` for XGBoost / LightGBM, ``LinearExplainer`` for
    linear models, etc.
    """
    explainer = shap.Explainer(model, X, feature_names=feature_names)
    return explainer(X)


def plot_feature_importance(
    shap_values: shap.Explanation,
    max_features: int = 20,
    save_path: str | None = None,
) -> plt.Figure:
    """Bar chart of mean |SHAP| values (global feature importance)."""
    fig, ax = plt.subplots(figsize=(10, max(6, max_features * 0.3)))
    shap.plots.bar(shap_values, max_display=max_features, ax=ax, show=False)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_shap_summary(
    shap_values: shap.Explanation,
    X: pd.DataFrame | np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Beeswarm plot showing feature value vs SHAP impact per observation."""
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, show=False)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

"""Model evaluation: diagnostic plots, metrics, and bias correction."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def compute_metrics(y_actual: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return R2, RMSE, MAE, and MAPE keyed by metric name."""
    mask = y_actual != 0
    mape = np.mean(np.abs((y_actual[mask] - y_pred[mask]) / y_actual[mask])) * 100
    return {
        "r2": r2_score(y_actual, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_actual, y_pred)),
        "mae": mean_absolute_error(y_actual, y_pred),
        "mape": mape,
    }


def make_diagnostic_plots(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    title: str = "",
) -> plt.Figure:
    """Two-panel figure: predicted-vs-actual scatter + residuals histogram.

    Includes an identity line, R2 annotation, and residual distribution stats.
    """
    residuals = y_actual - y_pred
    r2 = r2_score(y_actual, y_pred)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Predicted vs Actual
    ax1.scatter(y_actual, y_pred, alpha=0.3, s=10, color="#2563eb")
    lims = [
        min(y_actual.min(), y_pred.min()),
        max(y_actual.max(), y_pred.max()),
    ]
    ax1.plot(lims, lims, "k--", linewidth=1, label="Identity")
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title(f"{title} Predicted vs Actual")
    ax1.annotate(f"R\u00b2 = {r2:.4f}", xy=(0.05, 0.92), xycoords="axes fraction",
                 fontsize=11, fontweight="bold")

    # Residuals histogram
    ax2.hist(residuals, bins=40, color="#2563eb", alpha=0.7, edgecolor="white")
    ax2.axvline(0, color="black", linestyle="--", linewidth=1)
    ax2.set_xlabel("Residual (actual - predicted)")
    ax2.set_ylabel("Count")
    ax2.set_title(f"{title} Residuals")
    ax2.annotate(
        f"mean={residuals.mean():.4f}\nstd={residuals.std():.4f}",
        xy=(0.72, 0.85), xycoords="axes fraction", fontsize=9,
    )

    fig.tight_layout()
    return fig


def log_transform_bias_correction(y_residuals_log: np.ndarray) -> float:
    """Compute exp(sigma\u00b2 / 2) bias correction for log-normal targets.

    When predicting log(y) and exponentiating, the naive ``exp(y_hat)``
    underestimates ``E[y]``.  This multiplicative correction compensates.
    """
    sigma2 = np.var(y_residuals_log, ddof=0)
    return float(np.exp(sigma2 / 2))

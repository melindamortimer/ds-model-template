"""Champion model loading, prediction with corrections, and export."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient


def load_champion_model(
    model_name: str,
    config_path: str = "config.yaml",
):
    """Load the champion model from MLflow registry.

    Checks *config_path* for a ``pinned_version`` key first.  If not pinned,
    loads the model with the ``champion`` alias.

    Returns ``(model, metadata)`` where *metadata* is a dict with version,
    model_type, metrics, and tags.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")

    client = MlflowClient()
    pinned = config.get("mlflow", {}).get("pinned_version")

    if pinned:
        model_uri = f"models:/{model_name}/{pinned}"
        mv = client.get_model_version(model_name, str(pinned))
    else:
        model_uri = f"models:/{model_name}@champion"
        mv = client.get_model_version_by_alias(model_name, "champion")

    model = mlflow.sklearn.load_model(model_uri)

    metadata = {
        "version": mv.version,
        "model_type": mv.tags.get("model_type", "unknown"),
        "tags": dict(mv.tags),
    }
    return model, metadata


def predict_with_correction(
    model,
    X: pd.DataFrame,
    bias_correction: float = 1.0,
    log_target: bool = True,
) -> np.ndarray:
    """Predict and apply multiplicative bias correction.

    If *log_target* is ``True``, exponentiates predictions before applying
    the correction: ``exp(model.predict(X)) * bias_correction``.
    Otherwise: ``model.predict(X) * bias_correction``.
    """
    raw = model.predict(X)
    if log_target:
        return np.exp(raw) * bias_correction
    return raw * bias_correction


def export_predictions(
    predictions_df: pd.DataFrame,
    output_dir: str = "outputs/",
    filename: str = "predictions.csv",
    copy_to_app: bool = True,
) -> str:
    """Export predictions to CSV.

    If *copy_to_app* is ``True``, also copies to
    ``databricks-app/static/`` for the web viewer.

    Returns the output file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    predictions_df.to_csv(out_path, index=False)

    if copy_to_app:
        static_dir = Path("databricks-app/static")
        if static_dir.exists():
            shutil.copy2(out_path, static_dir / filename)

    return out_path


def write_model_metadata(
    model_name: str,
    version: str,
    metrics: dict,
    output_path: str = "databricks-app/static/model_metadata.json",
) -> None:
    """Write model metadata JSON for the Databricks app to display."""
    meta = {
        "version": int(version),
        "model_type": metrics.get("model_type", "unknown"),
        "r2_test": metrics.get("r2_test", "N/A"),
        "predictions_updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(meta, f, indent=2)

"""Model configuration, training loop with MLflow logging, and champion registration."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.base import BaseEstimator
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.evaluation import compute_metrics, make_diagnostic_plots

# ---------------------------------------------------------------------------
# Default model configurations.  Edit or extend this list for your project.
# Each dict has:
#   name       — identifier used in MLflow run names
#   estimator  — sklearn-compatible estimator instance
#   param_grid — optional dict for GridSearchCV (None = no tuning)
#   scale      — whether to include StandardScaler before the estimator
# ---------------------------------------------------------------------------
MODEL_CONFIGS: list[dict] = [
    {
        "name": "LassoCV",
        "estimator": LassoCV(cv=5, max_iter=10000),
        "param_grid": None,
        "scale": True,
    },
    {
        "name": "RidgeCV",
        "estimator": RidgeCV(cv=5),
        "param_grid": None,
        "scale": True,
    },
    {
        "name": "XGBRegressor",
        "estimator": XGBRegressor(random_state=42, n_jobs=-1),
        "param_grid": {
            "n_estimators": [100, 300, 500],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
        },
        "scale": False,
    },
    {
        "name": "LGBMRegressor",
        "estimator": LGBMRegressor(random_state=42, verbose=-1),
        "param_grid": {
            "n_estimators": [100, 300, 500],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
        },
        "scale": False,
    },
]


def train_and_log(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    config: dict,
    experiment_name: str,
    preprocessor: BaseEstimator | None = None,
) -> dict:
    """Train one model config and log everything to MLflow in a single run.

    Builds a ``Pipeline``:

    * *preprocessor* (if provided)
    * ``StandardScaler`` (if ``config["scale"]`` is ``True``)
    * *estimator* (wrapped in ``GridSearchCV`` if ``config["param_grid"]``)

    Returns a dict with ``run_id``, train/test metrics, and ``best_params``.
    """
    mlflow.set_experiment(experiment_name)
    model_name = config["name"]

    # Build pipeline steps
    steps: list[tuple] = []
    if preprocessor is not None:
        steps.append(("preprocessor", deepcopy(preprocessor)))
    if config.get("scale", True):
        steps.append(("scaler", StandardScaler()))

    estimator = deepcopy(config["estimator"])
    if config.get("param_grid"):
        estimator = GridSearchCV(
            estimator, config["param_grid"], cv=5, scoring="r2", n_jobs=-1,
        )
    steps.append(("model", estimator))
    pipe = Pipeline(steps)

    with mlflow.start_run(run_name=model_name) as run:
        pipe.fit(X_train, y_train)

        # Metrics
        y_pred_train = pipe.predict(X_train)
        y_pred_test = pipe.predict(X_test)
        train_metrics = compute_metrics(np.asarray(y_train), y_pred_train)
        test_metrics = compute_metrics(np.asarray(y_test), y_pred_test)

        # Log params
        model_step = pipe.named_steps["model"]
        params = {"model_type": model_name, "n_train": len(X_train), "n_test": len(X_test)}
        if isinstance(model_step, GridSearchCV):
            params["best_params"] = str(model_step.best_params_)
        if hasattr(model_step, "alpha_"):
            params["alpha"] = model_step.alpha_
        mlflow.log_params(params)

        # Log metrics
        mlflow.log_metrics({f"r2_train": train_metrics["r2"], f"rmse_train": train_metrics["rmse"]})
        mlflow.log_metrics({
            "r2_test": test_metrics["r2"],
            "rmse_test": test_metrics["rmse"],
            "mae_test": test_metrics["mae"],
            "mape_test": test_metrics["mape"],
        })

        # Diagnostic plots
        fig = make_diagnostic_plots(np.asarray(y_test), y_pred_test, title=model_name)
        mlflow.log_figure(fig, "test_diagnostics.png")

        # Log model artifact
        mlflow.sklearn.log_model(pipe, name="model")

        run_id = run.info.run_id

    best_params = None
    if isinstance(model_step, GridSearchCV):
        best_params = model_step.best_params_

    return {
        "name": model_name,
        "run_id": run_id,
        "pipeline": pipe,
        "r2_train": train_metrics["r2"],
        "r2_test": test_metrics["r2"],
        "rmse_train": train_metrics["rmse"],
        "rmse_test": test_metrics["rmse"],
        "mae_test": test_metrics["mae"],
        "mape_test": test_metrics["mape"],
        "best_params": best_params,
    }


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    configs: list[dict],
    experiment_name: str,
    preprocessor: BaseEstimator | None = None,
) -> pd.DataFrame:
    """Run all configs and return a comparison DataFrame sorted by test R2."""
    results = []
    for cfg in configs:
        result = train_and_log(X_train, y_train, X_test, y_test, cfg, experiment_name, preprocessor)
        results.append(result)
    df = pd.DataFrame(results)
    return df.sort_values("r2_test", ascending=False).reset_index(drop=True)


def register_champion(
    run_id: str,
    model_name: str,
    metric_key: str = "r2_test",
    tags: dict[str, str] | None = None,
) -> bool:
    """Register a model version if it beats the current champion.

    Compares the run's logged metric against the current ``champion`` alias.
    If better (or no champion exists), registers and sets the alias.

    The optional *tags* dict attaches arbitrary metadata to the version
    (e.g. ``{"bias_correction": "1.023"}``).

    Returns ``True`` if a new version was registered, ``False`` otherwise.
    """
    client = MlflowClient()

    # Get the candidate metric
    run = client.get_run(run_id)
    new_metric = run.data.metrics.get(metric_key)
    if new_metric is None:
        raise ValueError(f"Metric '{metric_key}' not found in run {run_id}")

    # Check current champion
    should_register = True
    try:
        current = client.get_model_version_by_alias(model_name, "champion")
        current_metric = float(current.tags.get(metric_key, "-1"))
        if new_metric <= current_metric:
            should_register = False
    except Exception:
        pass  # No champion exists yet

    if not should_register:
        return False

    # Register
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri, model_name)

    # Tag
    all_tags = {metric_key: str(round(new_metric, 6))}
    model_type = run.data.params.get("model_type", "unknown")
    all_tags["model_type"] = model_type
    if tags:
        all_tags.update(tags)
    for key, value in all_tags.items():
        client.set_model_version_tag(model_name, mv.version, key, value)

    # Set alias
    client.set_registered_model_alias(model_name, "champion", mv.version)
    return True

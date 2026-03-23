# DS Model Template

A reusable data science template for tabular ML projects with Databricks + MLflow.

Ships with LassoCV, RidgeCV, XGBoost, and LightGBM — compare models in one function call, auto-register the best to MLflow, and deploy a prediction viewer as a Databricks App.

## Quick Start

1. Clone this repo and rename:
   ```bash
   git clone <this-repo> my-project && cd my-project
   ```

2. Set up credentials:
   ```bash
   cp .env.example .env
   # Edit .env with your Databricks workspace credentials
   ```

3. Install dependencies:
   ```bash
   pip install -e .
   # or: poetry install
   ```

4. Work through the **Template Checklist** below, then run notebooks 1–5 in order.

## Template Checklist

All items marked `TODO: REPLACE` in the codebase. Grep for them:
```bash
grep -r "TODO: REPLACE" --include="*.py" --include="*.yaml" --include="*.toml" --include="*.html" .
```

| File | What to replace |
|------|----------------|
| `.env` | Databricks credentials (TOKEN, HOST, HTTP_PATH) |
| `config.yaml` | MLflow experiment name and registered model name |
| `pyproject.toml` | Project name, author, and any additional dependencies |
| `src/preprocessing.py` | Feature groups in `BasePreprocessor` (NUMERIC_FEATURES, CATEGORICAL_FEATURES, etc.) |
| `notebooks/1_eda.ipynb` | Data source SQL query |
| `notebooks/2_feature_engineering.ipynb` | Feature engineering SQL |
| `notebooks/3_model_training.ipynb` | Target column, train/test split logic |
| `notebooks/4_export_predictions.ipynb` | Prediction data query, output column selection |
| `databricks-app/templates/index.html` | App title, tab labels, CSV filename |

## Pipeline Overview

| # | Notebook | Purpose |
|---|----------|---------|
| 1 | `1_eda.ipynb` | Data exploration: profiling, distributions, correlations, missing data |
| 2 | `2_feature_engineering.ipynb` | Create feature table in Databricks (SQL joins + transformations) |
| 3 | `3_model_training.ipynb` | Compare models via `MODEL_CONFIGS`, log to MLflow, register champion |
| 4 | `4_export_predictions.ipynb` | Load champion model, predict, export CSV |
| 5 | `5_visualisations.ipynb` | SHAP feature importance + diagnostic plots |

## Module Reference

| Module | Key exports | Purpose |
|--------|------------|---------|
| `src/data.py` | `get_connection()`, `run_sql()` | Databricks SQL connection and query execution |
| `src/preprocessing.py` | `BasePreprocessor` | sklearn-compatible feature preprocessor with fit-time state |
| `src/models.py` | `MODEL_CONFIGS`, `compare_models()`, `register_champion()` | Model training loop with MLflow logging |
| `src/evaluation.py` | `compute_metrics()`, `make_diagnostic_plots()`, `log_transform_bias_correction()` | Metrics, diagnostic plots, bias correction |
| `src/shap_analysis.py` | `compute_shap_values()`, `plot_feature_importance()`, `plot_shap_summary()` | SHAP interpretability |
| `src/export.py` | `load_champion_model()`, `predict_with_correction()`, `export_predictions()` | Model loading, prediction, CSV export |

## Model Types

Default models in `MODEL_CONFIGS` (`src/models.py`):

- **LassoCV** — L1 regularisation with built-in CV alpha selection
- **RidgeCV** — L2 regularisation with built-in CV alpha selection
- **XGBRegressor** — Gradient boosted trees with GridSearchCV tuning
- **LGBMRegressor** — LightGBM with GridSearchCV tuning

To add a model, append a dict to `MODEL_CONFIGS`:

```python
{
    "name": "RandomForest",
    "estimator": RandomForestRegressor(random_state=42, n_jobs=-1),
    "param_grid": {"n_estimators": [100, 300], "max_depth": [5, 10]},
    "scale": False,
}
```

## Databricks App

The `databricks-app/` directory contains a Flask app for serving predictions to stakeholders.

1. Run notebook 4 to generate `predictions.csv` and `model_metadata.json` in `databricks-app/static/`
2. Deploy to Databricks Apps:
   ```bash
   databricks apps deploy --app-name <your-app> --source-code-path databricks-app/
   ```

## Project Structure

```
ds-model-template/
├── .env.example          # Databricks credentials template
├── config.yaml           # MLflow experiment + model config
├── pyproject.toml        # Dependencies
├── README.md             # This file
├── src/                  # Reusable Python modules
│   ├── data.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── shap_analysis.py
│   └── export.py
├── notebooks/            # Pipeline notebooks (run in order)
│   ├── 1_eda.ipynb
│   ├── 2_feature_engineering.ipynb
│   ├── 3_model_training.ipynb
│   ├── 4_export_predictions.ipynb
│   └── 5_visualisations.ipynb
├── databricks-app/       # Stakeholder-facing prediction viewer
│   ├── app.py
│   ├── app.yaml
│   └── templates/
│       └── index.html
└── outputs/              # Generated at runtime (.gitignored)
```

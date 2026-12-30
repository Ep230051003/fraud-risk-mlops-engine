# Fraud Risk Prediction & MLOps Monitoring Engine

End-to-end bank account fraud risk engine built on the **NeurIPS 2022 Bank Account Fraud (BAF)** dataset (1M applications, ~1.1% fraud prevalence). Combines leakage-free temporal modeling, business-cost threshold optimization, MLflow 3.x Model Registry (`@champion` alias), real-time FastAPI inference with cached SHAP reason codes, Evidently 0.7+ drift monitoring, and Docker Compose deployment.

## Architecture

1. **Data & Strict Temporal Splitting (`src/data.py`)**: Enforces chronological splits (Train: Months 0–4, Validation: Month 5, Out-of-Time Production: Months 6–7), drops the constant `device_fraud_count` column, and normalizes documented `-1`/negative missingness sentinels inside an sklearn transformer (`BAFMissingValueSanitizer`) while preserving valid negative values in `credit_risk_score` and `velocity_6h`.
2. **Feature Pipeline & Model Registry (`src/features.py`, `src/threshold.py`, `src/train.py`)**: Benchmarks Logistic Regression (balanced baseline), LightGBM, and XGBoost in MLflow 3.x. Tunes a 3-tier business-cost policy (`FN=$500`, `FP=$15`) strictly on Month 5 and promotes the winner to `models:/fraud-risk-model@champion` with threshold metadata tags.
3. **Real-Time Serving & Explainability (`app/`)**: FastAPI service loading `@champion` at startup with a cached `shap.TreeExplainer`. Aggregates one-hot SHAP values back to parent banking features to emit top-3 human-readable reason codes per prediction and logs served payloads to JSONL.
4. **Drift & Shock Monitoring (`monitoring/run_drift.py`)**: Uses Evidently 0.7+ (`Report`, `DataDriftPreset`, `ValueDrift("prediction")`, `include_tests=True`) to evaluate natural temporal drift (Month 5 vs. Months 6–7) and a simulated covariate-shift shock test, outputting HTML reports and a JSON retrain-alert gate.

## Benchmark Results (Champion: XGBoost v1)

| Metric | Validation (Month 5) | Out-of-Time (Months 6–7) |
|---|---|---|
| **PR-AUC** | `0.1868` | `0.1904` |
| **ROC-AUC** | `0.8957` | `0.8916` |
| **Recall @ 5% FPR** | `54.36%` | `54.17%` |
| **Brier Score** | `0.01056` | `0.01247` |

**Cost-Optimized Decision Policy (tuned on Month 5, `FN=$500`, `FP=$15`):**
* `APPROVE`: probability < `0.0209`
* `MANUAL_REVIEW`: `0.0209` ≤ probability < `0.1960`
* `BLOCK`: probability ≥ `0.1960`
* **Validation Cost Impact:** `$394,425` vs. `$683,890` at a default `0.50` threshold (**`$289,465` monthly savings**).

## Quickstart

### Local Development
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env

# 1. Start MLflow 3.x tracking server
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts

# 2. Train, benchmark, and register @champion
python -m src.train

# 3. Run drift & covariate-shift shock reports
python -m monitoring.run_drift

# 4. Run quality gates
ruff check .
pytest
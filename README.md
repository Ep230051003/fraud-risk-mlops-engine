# Fraud Risk Prediction & MLOps Monitoring Engine

End-to-end bank account fraud detection and MLOps platform built on the **NeurIPS 2022 Bank Account Fraud (BAF)** dataset (1,000,000 applications, ~1.1% fraud prevalence). Combines leakage-free temporal validation, asymmetric business-cost threshold optimization, MLflow 3.x Model Registry (`@champion` alias), low-latency FastAPI inference with cached SHAP reason codes, Evidently 0.7+ drift/shock monitoring, and Docker Compose deployment.

**Tech Stack:** Python 3.11+ · scikit-learn · XGBoost · LightGBM · SHAP · MLflow 3.x · Evidently 0.7+ · FastAPI · Docker Compose · pytest · ruff

---

## System Architecture

1. **Leakage-Free Data & Temporal Splits (`src/data.py`, `src/config.py`)**
   * Enforces strict chronological partitions: **Train** (Months 0–4), **Validation** (Month 5), and **Out-of-Time Production** (Months 6–7) with runtime anti-leakage assertions.
   * Drops the constant `device_fraud_count` column (`[0]` across all 1M rows) and removes `month` from the feature matrix.
   * Normalizes documented `-1` and negative missingness sentinels inside a stateless sklearn transformer (`BAFMissingValueSanitizer`) while preserving valid negative values in `credit_risk_score` and `velocity_6h`.

2. **Feature Engineering, Benchmarking & Registry (`src/features.py`, `src/threshold.py`, `src/train.py`)**
   * Wraps sentinel sanitization, missingness indicators, velocity burst ratios (`6h/24h`, `24h/4w`), `credit_limit_to_income`, and dense `ColumnTransformer` encoding in a single sklearn `Pipeline` to eliminate train/serve skew.
   * Benchmarks **Logistic Regression** (balanced baseline), **LightGBM**, and **XGBoost** in MLflow 3.x tracking `PR-AUC`, `ROC-AUC`, `Recall@5% FPR`, and `Brier Score`.
   * Optimizes a 3-tier business-cost policy (`FN=$500`, `FP=$15`) strictly on Month 5, evaluates frozen thresholds on Out-of-Time Months 6–7, and promotes the winner to `models:/fraud-risk-model@champion` with signature and threshold metadata tags.

3. **Real-Time Serving & Explainability (`app/`)**
   * FastAPI service loading `models:/fraud-risk-model@champion` and a cached `shap.TreeExplainer` during application startup (`lifespan`).
   * Aggregates one-hot encoded SHAP values back to parent banking features (preserving SHAP additivity) to emit the top 3 human-readable reason codes per prediction.
   * Logs every scored request and decision thread-safely to local JSONL (`artifacts/prediction_logs.jsonl`) for downstream monitoring.

4. **Automated Drift & Shock Monitoring (`monitoring/run_drift.py`)**
   * Built on the unified **Evidently 0.7+** API (`Report`, `DataDriftPreset`, `ValueDrift("prediction")`, `include_tests=True`).
   * Evaluates both **natural temporal drift** (Month 5 vs. Months 6–7) and a **simulated covariate-shift attack shock**, generating interactive HTML reports and a structured JSON retrain-alert gate (`retrain_alert: true/false`).

---

## Dataset & Temporal Split Audit

| Split | Calendar Months | Rows | Fraud Cases | Fraud Rate |
|---|---:|---:|---:|---:|
| **Train** | `0, 1, 2, 3, 4` | 675,666 | 6,740 | 1.00% |
| **Validation** | `5` | 119,323 | 1,411 | 1.18% |
| **Out-of-Time (OOT)** | `6, 7` | 205,011 | 2,878 | 1.40% |
| **Total** | `0–7` | **1,000,000** | **11,029** | **1.10%** |

*29 model features (24 numeric, 5 categorical) after dropping `fraud_bool`, `month`, and constant `device_fraud_count`.*

---

## Verified Benchmark Results (Champion: XGBoost v1)

Selected strictly on Month 5 validation performance and evaluated out-of-time with frozen thresholds:

| Metric | Validation (Month 5) | Out-of-Time (Months 6–7) |
|---|---:|---:|
| **PR-AUC** | `0.1868` | `0.1904` |
| **ROC-AUC** | `0.8957` | `0.8916` |
| **Recall @ 5% FPR** | `54.36%` | `54.17%` |
| **Brier Score** | `0.01056` | `0.01247` |

### Business-Cost Threshold Optimization (`FN = $500`, `FP = $15`)

| Operating Policy | Decision Rule | Validation Month 5 Cost |
|---|---|---:|
| **Approve All (No Model)** | Approve 100% of applications | `$705,500` |
| **Naive Default Threshold** | Flag if `p >= 0.50` | `$683,890` |
| **Cost-Optimized Champion** | `APPROVE < 0.0209` · `MANUAL_REVIEW 0.0209–0.1960` · `BLOCK >= 0.1960` | **`$394,425`** |
| **Monthly Cost Savings** | vs. default `0.50` threshold | **`$289,465` (-42.3%)** |

*At the tuned review threshold (`0.020905`), Validation recall reaches `62.37%` at `7.29%` FPR; at the auto-block threshold (`0.196020`), precision reaches `35.14%`. Out-of-time total cost across Months 6–7 (205,011 rows) is `$765,225`.*

---

## Drift & Covariate-Shift Monitoring (Evidently 0.7+)

Evaluated across `n = 25,000` sampled applications per window using `DataDriftPreset(drift_share=0.50)` and `ValueDrift("prediction")` (`include_tests=True`, normed Wasserstein threshold `0.10`):

| Monitoring Scenario | Drifted Features | Prediction Score Drift (Wasserstein) | Tests Failed | Retrain Alert |
|---|---:|---:|---:|:---:|
| **Natural Temporal (Month 5 vs. Months 6–7)** | 8 / 29 (27.6%) | `0.0567` (Pass) | 8 / 31 | `False` |
| **Simulated Covariate-Shift Shock** | 25 / 29 (86.2%) | `3.8255` (Fail) | 27 / 31 | `True` |

* **Natural stability:** Seasonal velocity shifts occur between Month 5 and Months 6–7, while predicted risk score distributions remain stable (`0.0567 < 0.10`)—consistent with stable OOT PR-AUC (`0.1904`)—avoiding false retrain triggers.
* **Shock sensitivity:** Under a simulated attack wave (velocity surge, credit-score drop, and device/channel mix collapse), both dataset drift (`86.2%`) and prediction drift (`3.83`) trip `retrain_alert: true`.

---

## Live API Response Example (`POST /api/v1/predict`)

Verified containerized response (`58.5 ms` end-to-end including preprocessing, XGBoost inference, cached SHAP calculation, and JSONL logging):

```json
{
  "request_id": "6e9728ec-c6a0-40aa-9e49-84fc7bdeb262",
  "fraud_probability": 0.001972,
  "decision": "APPROVE",
  "review_threshold": 0.020905,
  "block_threshold": 0.19602,
  "top_reasons": [
    {
      "feature": "velocity_4w",
      "impact": "increases_risk",
      "shap_value": 0.6971,
      "description": "Application velocity (4w) (6742.08) increases fraud risk (+0.697 log-odds)"
    },
    {
      "feature": "employment_status",
      "impact": "decreases_risk",
      "shap_value": -0.45241,
      "description": "Employment status (CB) decreases fraud risk (-0.452 log-odds)"
    },
    {
      "feature": "device_os",
      "impact": "decreases_risk",
      "shap_value": -0.44389,
      "description": "Device operating system (linux) decreases fraud risk (-0.444 log-odds)"
    }
  ],
  "model_version": "1",
  "model_alias": "champion",
  "model_name": "xgboost",
  "latency_ms": 58.5
}
```

### API Endpoints
* `GET /health` — Readiness check exposing loaded `@champion` version, model name, explainer status, and active thresholds.
* `POST /api/v1/predict` — Real-time single-application scoring with top-3 SHAP reason codes.
* `POST /api/v1/predict/batch` — Batch scoring (up to 1,000 applications per request).

---

## Project Structure

```text
fraud-risk-mlops-engine/
├── app/
│   ├── explainer.py          # Cached shap.TreeExplainer + parent-feature aggregation
│   ├── main.py               # FastAPI app factory, lifespan loader, and REST routes
│   ├── schemas.py            # Pydantic v2 request/response contracts
│   └── service.py            # MLflow @champion loader, scoring engine, JSONL logger
├── monitoring/
│   └── run_drift.py          # Evidently 0.7+ temporal drift & covariate-shift shock suite
├── src/
│   ├── config.py             # Feature schema, split bounds, sentinel columns, settings
│   ├── data.py               # Raw loader, schema validation, temporal split, sanitizer
│   ├── features.py           # Domain feature engineering & sklearn Pipeline factory
│   ├── threshold.py          # PR-AUC, Recall@5% FPR, Brier, cost optimizer & 3-tier router
│   └── train.py              # 3-model MLflow 3.x benchmark & @champion registration
├── tests/
│   ├── test_api.py           # FastAPI contract, SHAP top-3 sorting, batch & log tests
│   ├── test_data.py          # Anti-leakage temporal split & sentinel sanitizer tests
│   ├── test_drift.py         # Stationary pass vs. covariate-shock fail gate tests
│   └── test_threshold.py     # Metric bounds, cost optimization & 3-tier routing tests
├── Dockerfile
├── docker-compose.yml        # Multi-container MLflow 3.x + FastAPI stack
├── pyproject.toml
└── .env.example
```

---

## Quickstart

### 1. Environment Setup & Dataset Download

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env

# Download NeurIPS 2022 BAF Base.csv into data/raw/Base.csv
New-Item -ItemType Directory -Force -Path data/raw | Out-Null
python -c "import shutil, pathlib, kagglehub; p = pathlib.Path(kagglehub.dataset_download('sgpjesus/bank-account-fraud-dataset-neurips-2022')) / 'Base.csv'; shutil.copy(p, 'data/raw/Base.csv')"
```

### 2. Local MLflow Server, Training & Drift Monitoring

Start MLflow 3.x in a dedicated terminal:

```powershell
mlflow server `
  --host 127.0.0.1 `
  --port 5000 `
  --backend-store-uri sqlite:///mlflow.db `
  --artifacts-destination ./mlartifacts
```

In a second terminal, run data audit, 3-model training (`@champion` promotion), and drift reports:

```powershell
python -m src.data
python -m src.train
python -m monitoring.run_drift
```

Generated reports are saved under `artifacts/monitoring/` (`natural_drift_report.html`, `shock_drift_report.html`, and `drift_alert_summary.json`).

### 3. Containerized Serving (Docker Compose)

Stop any local host `mlflow`/`uvicorn` processes first so ports `5000` and `8000` are free, then launch the stack:

```powershell
docker compose up --build -d
docker compose ps
```

* **MLflow UI:** `http://localhost:5000`
* **FastAPI Swagger Docs:** `http://localhost:8000/docs`
* **Health Check:** `http://localhost:8000/health`

Tear down cleanly:

```powershell
docker compose down
```

### 4. Code Quality & Automated Tests

All tests run completely offline (no live MLflow server or raw `Base.csv` required):

```powershell
ruff check .
pytest
```

Verified baseline: `ruff check .` (0 errors) and `pytest` (15 passed, 0 warnings).

---

## Dataset Attribution

Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. (2022). *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation.* NeurIPS 2022 Datasets and Benchmarks Track.

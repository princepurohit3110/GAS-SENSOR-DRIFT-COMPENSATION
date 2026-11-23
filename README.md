# Gas Sensor Drift Compensation & Classification

A modular machine learning and interactive analytics application for detecting, compensating, and validating long-term sensor drift on the **UCI Gas Sensor Array Drift** dataset (13,910 observations, 128 sensor features, 10 chronological batches over 36 months, 6 target gases).

---

## Key Benchmark Results

Models are trained exclusively on **Batch 1** (80/20 stratified split) and evaluated without retraining on **Batches 2–10** using unsupervised batch-level statistics for drift compensation:

| Metric | Value |
| --- | --- |
| Selected Classifier | **Random Forest** (highest mean cross-batch accuracy) |
| Best Compensation Strategy | **Batch-wise Standardization** |
| Batch 1 Hold-out Accuracy | **96.63%** |
| Avg Cross-Batch Accuracy (Before) | **46.61%** (std 16.51 pp) |
| Avg Cross-Batch Accuracy (After) | **56.54%** (std 16.11 pp) |
| Mean Cross-Batch Improvement | **+9.94 pp** (relative error reduction: **18.61%**) |
| Batches Improved | **8 / 9** |
| Paired t-test / Wilcoxon (batch-level, n=9) | p = `0.0615` / p = `0.0547` |
| McNemar Exact Test (13,465 pooled samples) | **2,931** fixed vs **1,846** broken (p < `0.001`) |
| Bootstrap 95% CI (1,000 resamples) | **+8.04 pp** `[7.13, 9.01]` |

---

## Architecture & Project Layout

```text
.
├── run.py                              # Application entrypoint (Flask server)
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # Pytest configuration
├── data/
│   └── raw/                            # UCI batch1.dat ... batch10.dat dataset files
├── storage/                            # Runtime cache directory (analysis_cache.json)
├── src/sensor_drift/
│   ├── config.py                       # Immutable ExperimentSpec & RuntimePaths config
│   ├── data/
│   │   └── repository.py               # BatchDataset container, SVMLight parser & fingerprinting
│   ├── compensation/
│   │   ├── strategies.py               # Strategy pattern: Identity, Batch Z-Score, Reference Mean, CORAL
│   │   └── pipeline.py                 # DriftInferencePipeline (validate -> compensate -> scale -> predict)
│   ├── modeling/
│   │   ├── estimators.py               # LabelEncodedClassifier & model factory (RF, SVM, XGBoost)
│   │   └── evaluator.py                # Cross-batch protocol, metric aggregation & confusion matrices
│   ├── analytics/
│   │   ├── drift_metrics.py            # Two-sample KS, per-gas drift score, histograms & PCA projection
│   │   ├── statistics.py               # Paired t-test, Wilcoxon, Cohen's dz, McNemar, bootstrap, seeds
│   │   └── report_builder.py           # AnalysisService orchestrating evaluation & disk caching
│   ├── utils/
│   │   └── formatting.py               # Scalar rounding, percentage scaling & JSON normalization
│   └── web/
│       ├── __init__.py                 # Flask create_app() factory & AppRuntime container
│       ├── errors.py                   # Typed ApiError & JSON error handlers
│       └── routes.py                   # Views & /api Blueprints
├── templates/
│   └── dashboard.html                  # Semantic dashboard layout
├── static/
│   ├── css/                            # Modular stylesheets (tokens.css, layout.css, components.css)
│   └── js/                             # ES module frontend (core/ + views/ + main.js)
└── tests/
    ├── conftest.py
    ├── test_analytics.py               # Unit tests for KS, drift score & statistical tests
    ├── test_api.py                     # Flask test-client integration tests
    └── test_compensation.py            # Unit tests for alignment math & pipeline validation
```

---

## Implemented Capabilities

- **Unsupervised Drift Compensation Strategies**:
  - `none` — Uncompensated baseline
  - `batch_standardization` — Per-batch z-score normalization
  - `reference_mean` — Mean translation onto Batch 1
  - `reference_coral` — First- and second-order Correlation Alignment (CORAL) toward Batch 1
- **Drift Quantification**: Mean shift, log-variance ratio shift, pooled two-sample KS, class-stratified per-gas drift score, empirical distribution overlays, and Batch 1–fitted 2D PCA projections.
- **Statistical Validation**: Batch-level paired t-test and Wilcoxon signed-rank test, Cohen's $d_z$, 5-seed split stability, sample-level exact McNemar test, and 1,000-iteration bootstrap confidence intervals.
- **Interactive Dashboard & Live Inference API**: 11-view Chart.js dashboard with CSV export and a live 128-sensor predictor comparing compensated vs. uncompensated predictions side by side.

---

## Getting Started

### Prerequisites

- Python 3.11+

### Installation & Run

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:5000` in your browser.

> **Note:** On the first startup, the service computes the full multi-model, multi-seed drift analysis (~1 minute) and caches the serialized payload at `storage/analysis_cache.json`. Subsequent starts load from cache immediately whenever the raw data fingerprint is unchanged.

### Running Tests

```bash
pytest -v
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive analytics dashboard |
| `GET` | `/api/overview` | Dataset totals, selected model, best compensation method, and headline KPIs |
| `GET` | `/api/models` | Baseline Batch 1 hold-out metrics and cross-batch model selection summary |
| `GET` | `/api/confusion/<model_name>` | Batch 1 hold-out confusion matrix for `Random Forest`, `SVM`, or `XGBoost` |
| `GET` | `/api/cross-batch` | Uncompensated accuracy and degradation across Batches 2–10 |
| `GET` | `/api/eda` | Sensor summary stats, 128x128 correlation matrix, and batch/gas distributions |
| `GET` | `/api/drift` | Drift scores, mean/variance shifts, sensor trajectories, and PCA projections |
| `GET` | `/api/drift/distribution` | Raw vs. compensated histogram overlay (`?sensor=sensor_1&batch=10`) |
| `GET` | `/api/compensation` | Technique comparison, before/after metrics, per-gas recall/F1, and pooled confusion matrices |
| `GET` | `/api/statistics` | Paired tests, 5-seed stability, McNemar exact test, and bootstrap CI |
| `GET` | `/api/pipeline` | Deployment stages and exportable final results table |
| `GET` | `/api/sample` | Random real observation from a specified batch (`?batch=1..10`) |
| `POST` | `/api/predict` | Live 128-sensor gas classification comparing compensated vs. raw inference |

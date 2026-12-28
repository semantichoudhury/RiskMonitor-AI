# RiskMonitor AI

**Banking ML model monitoring, validation and model risk governance**

A reproducible portfolio extension of the open-source Model Drift Monitor project. RiskMonitor AI simulates model monitoring over configurable periods using synthetic data and the public UCI Default of Credit Card Clients dataset. It combines drift diagnostics, predictive performance, calibration, outcome availability, issue management and versioned reporting in a Streamlit dashboard.

This is an independent demonstration project, not an employer system or a production/regulatory compliance solution.


## Dashboard Screenshots

### Model Monitoring Overview
![Dashboard](docs/dashboard.png)

### Data and Model Drift Analysis
![Drift Analysis](docs/drift.png)

### Champion-Challenger Performance
![Performance](docs/performance.png)

### Calibration Analysis
![Calibration](docs/calibration.png)

### Model Risk Governance
![Governance](docs/governance.png)

### Governance Audit History
![Audit History](docs/governance_audit.png)

### Executive Monitoring Report
![Executive Report](docs/executive_report.png)

## What the project demonstrates

| Area | Capabilities |
| --- | --- |
| Model comparison | Separately trained logistic regression champion and gradient-boosting challenger (XGBoost in UCI mode) |
| Stability monitoring | Score and feature PSI, categorical PSI and exploratory two-sample KS tests |
| Performance | ROC AUC, Gini, precision, recall, F1 and overall bootstrap AUC intervals |
| Calibration | Brier score, predicted versus observed default rates, reliability diagram, probability-band diagnostics and weighted expected calibration error |
| Delayed outcomes | Explicit outcome coverage, unavailable performance metrics when labels have not matured, and clearly labelled historical calibration fallback |
| Data quality | Schema checks, missing feature values, duplicate sampled record IDs and label coverage |
| Governance | Illustrative configurable alert thresholds, persistent issue register, ownership, due dates, review decisions and audit history |
| Reporting and model inventory | Versioned model artifacts, reference dataset fingerprints, model hashes, CSV results and executive HTML report |
| Optional integration | Local MLflow experiment tracking, read-only FastAPI endpoints and a one-shot automation entry point |

## Architecture

```mermaid
flowchart TD
    A[Synthetic or public UCI data] --> B[Stratified train / reference / held-out split]
    B --> C[Train champion and challenger]
    B --> D[Simulated monitoring cycles]
    C --> D
    D --> E[Drift and data quality]
    D --> F[Performance and calibration]
    E --> G[Alerts and review signals]
    F --> G
    G --> H[SQLite governance and audit history]
    E --> I[CSV and versioned artifacts]
    F --> I
    H --> J[Streamlit dashboard and executive report]
    I --> J
    I --> K[Optional read-only API / MLflow]
```

## Data and methodology

- **Synthetic:** Reproducible simulated classification data.
- **UCI:** [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), I-Cheng Yeh (2009), UCI Machine Learning Repository, [DOI: 10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0.
- Four non-demographic UCI features: credit limit, repayment status, recent bill amount and recent payment amount.
- Stratified random train/reference/monitoring-pool split (60% / 20% / 20%). Each monitoring cycle resamples held-out records with progressively changing selection weights; these are simulated periods, not chronological production months.
- The default configuration simulates 12 cycles, with outcome labels withheld from cycle 10. The separate all-labels configuration enables a fully matured-outcome scenario.
- PSI thresholds, classification threshold and AUC investigation triggers are configurable illustrative settings, not regulatory requirements.

## Run locally

Python 3.11 recommended. The following commands assume a compatible Python environment is active and that you are in the repository root. Apple Silicon users should prefer an arm64 Python environment.

Install enhancement dependencies (the constraints file records the NumPy/PyArrow compatibility settings used in the Mac setup):

```bash
python -m pip install --only-binary=:all: -c riskmonitor_constraints.txt -r riskmonitor_requirements.txt
```

Run the synthetic monitoring demonstration:

```bash
python monitoring_custom.py
python -m streamlit run custom_dashboard.py
```

Open http://localhost:8501. Select a dataset, run, model and monitoring cycle in the sidebar. In the default delayed-label scenario, cycle 9 has labelled calibration results; cycle 12 should display a warning and cycle 9's historical calibration, explicitly identified as historical.

For the public credit default dataset:

```bash
python -m pip install --only-binary=:all: -c riskmonitor_constraints.txt ucimlrepo xgboost
python monitoring_custom.py --uci
```

For the fully labelled synthetic scenario:

```bash
python monitoring_custom.py --config riskmonitor_config_all_labels.json
```

Select the latest appropriate run in the dashboard. Each run is retained in local run history.

## Testing and reporting

```bash
python -m unittest discover -s tests -p test_custom_monitor.py -v
python riskmonitor_report.py --dataset uci
```

For the synthetic report, use `--dataset synthetic`. Generated files are stored locally under `artifacts/custom/<dataset>/`. Review results and use only calculated, non-sensitive evidence when reporting project metrics. For upstream tests, install its own requirements and run `python -m pytest -v`.

## Optional modules

After the core demonstration works, see [RISKMONITOR_SETUP.md](RISKMONITOR_SETUP.md) for optional MLflow and API setup. Use your environment's constraints during additional installations.

- `riskmonitor_api.py`: local read-only API, not an authenticated production service.
- `monitoring_scheduler.py`: one-shot monitoring entry point; configuring an actual recurring job is a separate task.
- `monitoring_custom.py --mlflow`: optional local experiment tracking.

## Repository structure

| File | Purpose |
| --- | --- |
| `monitoring_custom.py` | Train models, simulate periods and calculate monitoring metrics |
| `custom_dashboard.py` | Interactive Streamlit monitoring dashboard |
| `riskmonitor_config.json` | Default monitoring thresholds and delayed-label scenario |
| `riskmonitor_config_all_labels.json` | Fully labelled simulation configuration |
| `riskmonitor_store.py` | SQLite run history, issue and audit persistence |
| `riskmonitor_report.py` | Executive HTML report |
| `riskmonitor_api.py` | Optional local read-only API |
| `monitoring_scheduler.py` | One-shot run automation |
| `tests/test_custom_monitor.py` | Metric and integration tests |
| `RISKMONITOR_SETUP.md` | Enhancement installation guide |
| `VALIDATION.md` | Initial package validation notes (not a record of every subsequent test run) |
| `src/`, `app.py`, `streamlit_app.py` | Preserved upstream implementation |

## Limitations and interpretation

- Missing outcomes are not imputed as non-defaults; current calibration and performance remain unavailable until labels are known.
- Threshold breaches are investigation signals, not proof of model failure or causal concept drift. KS p-values are exploratory and not adjusted for multiple testing.
- Calibration is descriptive and ECE depends on probability bands and sample size. No fairness, regulatory certification or live performance conclusions are claimed.
- Simulated periods may sample the same held-out observations across cycles; real time-based validation would require genuinely chronological data.
- The issue register is a local human-review demonstration, not an enterprise access-controlled workflow. No automatic promotion, retraining or deployment is performed.
- Generated model binaries, local databases, prediction-level reference data and secrets are kept out of Git.

## Roadmap

- Actual delayed-label ingestion and reconciliation with frozen predictions.
- Configurable data contracts and batch ingestion.
- More complete calibration uncertainty, drift attribution and alert triage.
- Automated continuous integration, reproducible environment checks and a model monitoring demonstration workflow.
- Assessment of subgroup stability and fairness with appropriately sourced data and explicit limitations.

## Attribution and licence

This repository builds on [Engineer-SHE/Model-Drift-Monitor](https://github.com/Engineer-SHE/Model-Drift-Monitor). The original source, licence, attribution and documentation are retained. RiskMonitor AI adds separate banking-oriented monitoring, calibration, governance, reporting and integration modules. See [LICENSE](LICENSE) for the upstream licence terms.

The original repository documentation is preserved below.


---

# Model Drift Monitor

Model Drift Monitor is a reference implementation of a **model monitoring system** that detects when a machine learning model is no longer performing as expected due to **data drift** or **concept drift**. The project combines statistical tests, performance tracking, and interactive visualisations to support decision making.

## Features

- **Baseline Calculation** – Compute histograms, means, and standard deviations for each feature in the training data and persist the statistics for future comparisons.
- **Data Drift Detection** – Monitor incoming feature distributions using:
  - Population Stability Index (PSI)
  - Kolmogorov–Smirnov (KS) test
  - Chi-square test for categorical variables
- **Concept & Performance Monitoring** – Track rolling performance metrics (accuracy, precision, recall, ROC AUC) and flag degradations when thresholds are breached.
- **Visualisation & Alerts** – Generate Plotly-based drift heatmaps, PSI trends, and performance metric charts. Alerts can be raised when metrics drop below configured thresholds.
- **Evidently Integration** – Optionally build interactive HTML reports using [Evidently AI](https://www.evidentlyai.com/).
- **Streamlit Dashboard** – Launch an interactive dashboard (`streamlit run streamlit_app.py`) to explore drift and upload predictions for monitoring.

## Getting Started

### Installation

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install -e .

# Fix NumPy compatibility issue (if needed)
pip install "numpy<2"
```

**Note:** If you encounter NumPy compatibility errors, downgrade NumPy to version 1.x using `pip install "numpy<2"`.

The project depends on `pandas`, `numpy`, `scipy`, `scikit-learn`, `plotly`, `streamlit`, and `evidently`.

### Quick Demo

Run the sample workflow which trains a logistic regression model on synthetic data, generates drifted observations, and exports reports and metrics:

```bash
python app.py --output artifacts
```

Generated artefacts include:

- `baseline.json` – persisted baseline statistics
- `drift_summary.csv` – per-feature drift results
- `drift_heatmap.html` – interactive Plotly visualisation
- `metrics.csv` – classification metrics on the drifted dataset

### Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

Use the sidebar controls to simulate different levels of label flips and feature drift. Upload a CSV file containing `y_true`, `y_pred`, and optional `y_proba` columns to evaluate performance metrics in real time.

## Project Structure

```
Model-Drift-Monitor/
├── app.py                  # CLI demo for the monitoring workflow
├── streamlit_app.py        # Streamlit dashboard
├── src/model_drift_monitor/
│   ├── __init__.py
│   ├── baseline.py         # Baseline statistics utilities
│   ├── drift.py            # PSI, KS, Chi-square drift detection
│   ├── performance.py      # Performance metrics and alerts
│   ├── reporting.py        # Evidently AI integration
│   ├── synthetic.py        # Synthetic dataset generation
│   └── visualization.py    # Plotly visualisations
└── tests/                  # Pytest-based unit tests
```

## Testing

```bash
pytest
```

## License

This project is licensed under the terms of the [MIT License](LICENSE).

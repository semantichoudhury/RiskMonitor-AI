# RiskMonitor AI | Enhancement files

These are new portfolio-demo extension files for the public MIT-licensed upstream repository:
https://github.com/Engineer-SHE/Model-Drift-Monitor

Keep its original LICENSE, attribution, files and tests. The extensions are separate; they do not replace the upstream source. Use public or synthetic data only.

## 1. Install safely on Apple Silicon

From VS Code Terminal, use the native Conda environment you created:

```bash
conda activate riskmonitor_arm
python -c "import platform; print(platform.machine())"
cd ~/Documents/AI_ML_Portfolio/RiskMonitor-AI
```

The architecture must be arm64. If missing, install core packages with Conda instead of compiling from source:

```bash
conda install --override-channels -c conda-forge numpy=1.26 "pandas<3" scipy scikit-learn joblib streamlit
```

For the original upstream, follow the earlier instructions to install its other dependencies and editable package. This enhancement code does not use Evidently directly; the upstream project remains separate.

## 2. Copy the files

Unzip RiskMonitor_AI_Enhancements.zip. Copy the contents of the extracted RiskMonitor_AI_Enhancements folder into your cloned RiskMonitor-AI root. Merge the tests folder, preserving the existing tests. If you created older copies of monitoring_custom.py or custom_dashboard.py, back them up before replacing those files with this version. Do not overwrite the upstream README, LICENSE or .gitignore.

Make sure the tests folder contains test_custom_monitor.py; the project root should contain monitoring_custom.py, custom_dashboard.py, riskmonitor_config.json, riskmonitor_store.py, riskmonitor_report.py, riskmonitor_api.py, monitoring_scheduler.py and this setup guide.

Create a development branch if not already created:

```bash
git switch -c feature/banking-risk-monitoring
```

If the branch already exists, run git switch feature/banking-risk-monitoring instead.

## 3. Run and test

```bash
python monitoring_custom.py
python -m unittest discover -s tests -p test_custom_monitor.py -v
python -m streamlit run custom_dashboard.py
```

Open http://localhost:8501 if your browser does not open. Start in Synthetic mode; select a model and monitoring cycle. Cycles 10–12 have delayed labels. Test issue review by setting an owner, due date, decision and evidence note; this is a local SQLite write with an audit log, not automatic retraining.

Outputs: artifacts/custom/synthetic/ includes six result CSVs, latest run ID, issue register, SQLite run/issue history, HTML report and versioned model artifacts under runs/. Run history persists across reruns. Latest CSV files are overwritten; previous run outputs are archived. The separate UCI mode writes artifacts/custom/uci/.

## 4. Optional public credit data and XGBoost

```bash
conda install --override-channels -c conda-forge py-xgboost
python -m pip install --only-binary=:all: ucimlrepo
python monitoring_custom.py --uci
python -m streamlit run custom_dashboard.py
```

UCI dataset: I-Cheng Yeh, *Default of Credit Card Clients* (2009), UCI Machine Learning Repository, DOI 10.24432/C55S3H (CC BY 4.0). https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Four selected features: credit limit, repayment status, recent bill amount and recent payment amount. Non-demographic features only, as an initial demonstration. Stratified random train/reference/monitoring pool splits; each simulated cycle resamples held-out records with changed selection weights. Held-out records may recur across cycles, so these are not true chronological production periods. The machine-learning models are fitted separately on the same training set. No claims of live production monitoring, causal concept drift, fairness compliance or regulatory certification.

## 5. Optional MLflow tracking

```bash
conda install --override-channels -c conda-forge mlflow
python monitoring_custom.py --mlflow
mlflow ui --backend-store-uri sqlite:///artifacts/custom/synthetic/mlflow.sqlite
```

Open http://localhost:5000. Local tracking logs parameters, reference metrics, period metrics when available, model artifacts and the config. For UCI use --uci --mlflow and the UCI database path. No production registry service is required.

## 6. Optional API and automation entry point

```bash
conda install --override-channels -c conda-forge fastapi uvicorn
python -m uvicorn riskmonitor_api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. This is a read-only local demo, not an authenticated public API.

```bash
python monitoring_scheduler.py
```

The one-shot automation entry point runs the monitoring pipeline and creates a new run and report. No recurring system job has been installed.

## 7. Publish responsibly

Append to the existing .gitignore (do not overwrite): artifacts/, .venv/, .env, __pycache__/, mlruns/, .DS_Store. Keep original licence and upstream attribution. Document public data source, simulated periods, selected features, hold-out split, illustrative thresholds, results and limitations. Do not commit employer data, raw reference files, local databases, model binaries or secrets.

```bash
git status
git add monitoring_custom.py custom_dashboard.py riskmonitor_config.json riskmonitor_store.py riskmonitor_report.py riskmonitor_api.py monitoring_scheduler.py RISKMONITOR_SETUP.md riskmonitor_requirements.txt VALIDATION.md tests/test_custom_monitor.py
git commit -m "Add multi-model monitoring and governance extensions"
git push -u origin feature/banking-risk-monitoring
```

Review and merge into your fork only after tests and local checks pass. Add a README section that credits upstream and distinguishes your adaptations.

## Technical decisions and limitations

- Thresholds are configurable examples, not regulatory standards. PSI uses fixed reference quantiles, outer overflow bins and probability smoothing. Missing values are excluded from numerical PSI and counted in data quality.
- KS p-values are raw exploratory tests, not adjusted for multiple comparisons; no automatic concept drift conclusion. AUC decline flags a human investigation.
- Label availability is explicit; missing AUC stays missing. Bootstrap AUC intervals are descriptive and assume independent observations within the sample, not across cycles. Threshold 0.5 is illustrative, not optimized.
- Governance records show human decisions and audit entries, not secure multi-user controls or automated production retraining.
- The code can run locally without MLflow or API extras. UCI/XGBoost requires a separate dependency install and internet access.
- This code is a starting implementation. Inspect test output and understand each method before using it on your resume.

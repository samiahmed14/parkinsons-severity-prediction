# Parkinson’s Disease Severity Prediction

**Patient-aware regression | Statistical modeling | Machine learning**

Can demographic and acoustic biomarkers estimate the total Unified Parkinson’s Disease Rating Scale (UPDRS) in previously unseen patients? This portfolio project investigates that question with a leakage-aware regression benchmark, reproducible experiments and transparent limitations.

**5,875 recordings** · **42 patients** · **19 predictors** · **6 model families** · **7 feature subsets**

![Model comparison](results/figures/model_comparison.png)

## Key findings

| Model | Grouped CV RMSE | Held-out RMSE | Held-out MAE | Held-out R² |
|---|---:|---:|---:|---:|
| Mean baseline | — | 13.033 | 10.175 | -0.178 |
| OLS | 9.487 | 14.550 | 11.797 | -0.468 |
| Ridge | **9.228** | 14.060 | 11.376 | -0.370 |
| SVR | 9.571 | 13.672 | 10.762 | -0.296 |
| Bagging | 10.483 | 14.782 | 11.765 | -0.515 |
| Random Forest | 9.956 | **12.882** | 10.523 | -0.151 |
| XGBoost | 10.034 | 13.921 | 11.103 | -0.344 |

These values come from the original notebook and report, not from a new full grid search. Each row represents the configuration selected using training CV within its family. The overall CV-selected model was Ridge. An additional Random Forest candidate achieved 12.865 held-out RMSE, but inspecting multiple validation candidates makes that a descriptive result, not an independent test estimate. The CV-selected Random Forest improves over the mean baseline by only about 1.2%. All observed held-out R² values are negative.

![Patient-level residual error](results/figures/patient_errors.png)

## Methodology

1. Split by patient, not by recording: 33 training patients (4,610 rows) and 9 validation patients (1,265 rows).
2. Exclude subject identifier and motor UPDRS from the feature matrix.
3. Compare seven feature subsets, including demographics only and voice only.
4. Perform five-fold GroupKFold CV on training patients; fit scaling inside the pipeline.
5. Select configurations by CV RMSE, refit on all training patients, evaluate on held-out patients.
6. Compare against a mean baseline. Inspect patient-level error, cluster-robust OLS inference, VIF and residual diagnostics in the original notebook.
7. The modular runner also computes descriptive patient-cluster bootstrap RMSE intervals.

## Run locally

Python 3.12 recommended. The public data is included, so no separate download is required.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.train
python -m src.visualize
```

Default training reproduces the six originally selected configurations, rather than rerunning their entire grid. To perform the full training-only search across all feature subsets, use `python -m src.train --full` (can take substantial time). If XGBoost is unavailable, add `--skip-xgb`. Results are generated under `results/reproduced/`, separate from the original study.

**Verification run:** the included reproduction used Python 3.12 and scikit-learn 1.8.0, with XGBoost skipped (not installed in the verification environment). Five model families and the baseline ran successfully. Held-out errors closely matched the historical values; grouped-CV scores differ from the saved original notebook, potentially due to software-version/group-fold assignment differences. The new run selected Random Forest by CV, whereas the original study selected Ridge. Do not conflate the two sets of results. The full grid search was not rerun.

### Interactive dashboard

```bash
streamlit run app.py
```

Alternatively, open `dashboard.html` directly in a browser to explore original findings without Python or internet.

### Research prediction API

```bash
python -m src.train
uvicorn src.api:app --reload
```

Open http://127.0.0.1:8000/docs. Use GET /schema to retrieve the exact feature names, then POST /predict with a JSON object containing a features dictionary. This is an academic demonstration only, not a clinical service. The supplied ZIP includes a locally fitted demonstration artifact from the verification run; retrain after changing scikit-learn versions. The Streamlit interface was syntax-checked but not launched in the verification environment.

## Repository layout

```text
data/           public dataset and attribution
notebooks/      original analysis with saved outputs
src/            data, models, evaluation, training, visualizations, API
results/        original metrics, charts and separate reproduced outputs
models/         model artifact generated locally
reports/        original academic report and showcase
tests/          data contract and group leakage checks
app.py          interactive Streamlit dashboard
dashboard.html portable results explorer
.github/        continuous integration
```

## Limitations and responsible use

Repeated recordings are not independent patients. The dataset is small, and the nine-patient validation set produces uncertain estimates; the bootstrap intervals are descriptive and conditional on the fitted model. The original target scores are interpolated clinical assessments, not a new diagnosis. No model demonstrated a substantial improvement over baseline for new patients. Further work could include repeated nested group CV, external validation, patient-level calibration and richer features.

This project is educational and is **not a medical diagnostic, treatment or monitoring tool**.

## Credits

Original STA 5703 Data Mining I group project at the University of Central Florida: **Logan Ehlers, Alex Rizzo and Sami Ahmed Mohammed**. The GitHub-oriented modular pipeline, dashboard, API, tests and documentation are portfolio extensions. Original report and saved notebook results are retained. Confirm collaborators' permission before publicly redistributing course work; no code reuse license is asserted for the shared academic materials.

Dataset: Tsanas & Little (2009), [Parkinsons Telemonitoring](https://doi.org/10.24432/C5ZS3N), UCI Machine Learning Repository, CC BY 4.0.

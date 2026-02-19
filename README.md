# Postoperative Deterioration Risk ML Pipeline (MIMIC-IV Demo)

This project provides a complete, modular, beginner-readable machine learning pipeline to predict **early postoperative clinical deterioration risk** from structured ICU data.

## What this now produces ("next steps" completed)

When you run the pipeline, it now creates:

- Trained model artifacts (`best_model.joblib`, metadata)
- Core evaluation outputs (ROC, confusion matrix, calibration curve)
- SHAP explainability outputs (global + local)
- A machine-readable metrics table (`metrics_summary.csv`)
- Judge-friendly case-study examples (`judge_case_studies.csv`)
- Basic subgroup report by sex (`subgroup_metrics_by_sex.csv`)

All outputs are saved under your `--output-dir` (default: `artifacts/`).

## Project structure

- `data_loader.py` - load CSV/SQLite MIMIC tables and build postoperative adult cohort.
- `features.py` - first-24h feature engineering + proxy target (`deterioration_24h`).
- `train.py` - preprocessing pipeline, model training, cross-validation, tuning, model persistence.
- `evaluate.py` - evaluation metrics, ROC/confusion matrix/calibration plotting, SHAP explainability, case-study + subgroup exports.
- `main.py` - end-to-end runner for the full ML workflow.
- `app.py` - Streamlit mini app for interactive prediction + SHAP contributions.
- `config.py` - simple path/seed configuration.
- `requirements.txt` - Python dependencies.

## Data layout support

The loader supports both:

1) Flat CSV layout:
- `data/patients.csv`
- `data/admissions.csv`
- `data/icustays.csv`
- `data/chartevents.csv`
- `data/labevents.csv`

2) Official MIMIC-IV Demo folder layout:
- `data/hosp/patients.csv`
- `data/hosp/admissions.csv`
- `data/hosp/labevents.csv`
- `data/hosp/d_labitems.csv`
- `data/icu/icustays.csv`
- `data/icu/chartevents.csv`
- `data/icu/d_items.csv`


## Open and run in VS Code

1. Open this repository folder in VS Code.
2. Run **Terminal → Run Task → Create venv**.
3. Run **Terminal → Run Task → Install dependencies**.
4. Press `F5` and choose:
   - **Python: Run main pipeline** or
   - **Python: Run Streamlit app**

Preconfigured VS Code files are included in `.vscode/`:
- `extensions.json` (recommended extensions)
- `settings.json` (Python interpreter + editor defaults)
- `tasks.json` (setup/install/run tasks)
- `launch.json` (debug/run profiles)

## Run pipeline

```bash
python main.py --data-dir data --output-dir artifacts
```

SQLite mode:

```bash
python main.py --use-sqlite --sqlite-path data/mimic_demo.db --output-dir artifacts
```

## Run app

```bash
streamlit run app.py
```

## Science fair / judge checklist

After running `main.py`, include these files in your presentation:

- `metrics_summary.csv`
- `roc_curve.png`
- `calibration_curve.png`
- `confusion_matrix.png`
- `shap_summary.png`
- `shap_local_waterfall.png`
- `judge_case_studies.csv`
- `subgroup_metrics_by_sex.csv`

## Notes

- The project uses a **proxy postoperative flag** and **proxy deterioration label** when explicit indicators are not available in demo data.
- Random seeds are used for reproducibility.
- This is for research/education and not for clinical deployment.

## Required data citation

When using this dataset, cite:

Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). *MIMIC-IV Clinical Database Demo* (version 2.2). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/dp1f-ex47

Also include the standard PhysioNet citation:

Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation [Online]*, 101(23), e215-e220. RRID:SCR_007345.

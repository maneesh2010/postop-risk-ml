# Science Fair Next Steps Guide

## 1) Run the full training pipeline

```bash
python main.py --data-dir data --output-dir artifacts
```

## 2) Verify required outputs exist

- `artifacts/metrics_summary.csv`
- `artifacts/roc_curve.png`
- `artifacts/calibration_curve.png`
- `artifacts/confusion_matrix.png`
- `artifacts/shap_summary.png`
- `artifacts/shap_local_waterfall.png`
- `artifacts/judge_case_studies.csv`
- `artifacts/subgroup_metrics_by_sex.csv`

## 3) Build your presentation narrative

Use this flow:
1. Clinical problem: early post-op deterioration is dangerous.
2. Data source: MIMIC-IV Demo.
3. Method: first 24h feature engineering + compare 3 models.
4. Result quality: ROC AUC + precision/recall + calibration.
5. Explainability: SHAP global + local examples.
6. Fairness check: subgroup metrics by sex.
7. Limitation: proxy endpoint, demo-size sample.
8. Future work: external validation + stronger outcomes.

## 4) Demo in front of judges

```bash
streamlit run app.py
```

Show one low-risk and one high-risk example using values from
`judge_case_studies.csv`.

## 5) Scientific follow-up recommendations

- Add temporal split validation.
- Add confidence intervals via bootstrapping.
- Add additional subgroup analyses (age buckets, admission types).
- Replace proxy endpoint with explicit clinical deterioration events when available.

## 6) Required citation

Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). *MIMIC-IV Clinical Database Demo* (version 2.2). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/dp1f-ex47

Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation [Online]*, 101(23), e215-e220. RRID:SCR_007345.

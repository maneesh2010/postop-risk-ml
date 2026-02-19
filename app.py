"""Streamlit app for postoperative deterioration risk prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st


ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"


@st.cache_resource
def load_pipeline():
    """Load persisted model pipeline once."""
    return joblib.load(MODEL_PATH)


def risk_bucket(prob: float) -> str:
    """Convert probability to low/medium/high risk category."""
    if prob < 0.33:
        return "Low"
    if prob < 0.66:
        return "Medium"
    return "High"


def main() -> None:
    """Render Streamlit interface."""
    st.set_page_config(page_title="Post-op Deterioration Risk", layout="wide")
    st.title("Postoperative Deterioration Risk Predictor")
    st.write("Enter patient features to estimate the probability of deterioration within 24 hours.")

    model = load_pipeline()

    with st.form("patient_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=110, value=65)
            sex = st.selectbox("Sex", ["M", "F", "Unknown"])
            icu_los_hours = st.number_input("ICU length of stay (hours)", min_value=0.0, value=24.0)
            comorbidity_count_proxy = st.number_input("Comorbidity count proxy", min_value=0, value=2)
        with col2:
            mean_heart_rate = st.number_input("Mean heart rate", min_value=20.0, max_value=220.0, value=95.0)
            min_sbp = st.number_input("Minimum systolic blood pressure", min_value=40.0, max_value=250.0, value=100.0)
            max_resp_rate = st.number_input("Maximum respiratory rate", min_value=5.0, max_value=80.0, value=24.0)
            min_spo2 = st.number_input("Minimum oxygen saturation", min_value=50.0, max_value=100.0, value=93.0)

        submitted = st.form_submit_button("Predict risk")

    if submitted:
        patient_df = pd.DataFrame(
            [
                {
                    "age": age,
                    "sex": sex,
                    "icu_los_hours": icu_los_hours,
                    "comorbidity_count_proxy": comorbidity_count_proxy,
                    "mean_heart_rate": mean_heart_rate,
                    "min_sbp": min_sbp,
                    "max_resp_rate": max_resp_rate,
                    "min_spo2": min_spo2,
                }
            ]
        )

        prob = float(model.predict_proba(patient_df)[0, 1])
        bucket = risk_bucket(prob)

        st.metric("Predicted deterioration risk", f"{prob:.1%}")
        st.write(f"Risk category: **{bucket}**")

        # SHAP local explanation for this single patient.
        preprocessor = model.named_steps["preprocessor"]
        estimator = model.named_steps["model"]
        transformed = preprocessor.transform(patient_df)
        feature_names = preprocessor.get_feature_names_out()
        transformed_df = pd.DataFrame(transformed, columns=feature_names)

        explainer = shap.Explainer(estimator, transformed_df)
        shap_values = explainer(transformed_df)
        contrib = pd.Series(shap_values.values[0], index=feature_names)
        top = contrib.abs().sort_values(ascending=False).head(10).index

        st.subheader("Top contributing features (SHAP)")
        st.bar_chart(contrib.loc[top])


if __name__ == "__main__":
    main()

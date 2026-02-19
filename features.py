"""Feature engineering for postoperative deterioration prediction."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


VITAL_MAP = {
    "heart rate": "heart_rate",
    "hr": "heart_rate",
    "respiratory rate": "resp_rate",
    "rr": "resp_rate",
    "temperature": "temperature",
    "temp": "temperature",
    "spo2": "spo2",
    "o2 saturation": "spo2",
    "oxygen saturation": "spo2",
    "systolic blood pressure": "sbp",
    "diastolic blood pressure": "dbp",
    "mean blood pressure": "mbp",
    "mean arterial pressure": "mbp",
}

LAB_MAP = {
    "lactate": "lactate",
    "creatinine": "creatinine",
    "wbc": "wbc",
    "white blood cell": "wbc",
}


def _get_stay_id_column(df: pd.DataFrame) -> str:
    for col in ["stay_id", "icustay_id"]:
        if col in df.columns:
            return col
    raise ValueError("Could not find stay_id or icustay_id column")


def _within_first_24h(events: pd.DataFrame, cohort: pd.DataFrame, event_time_col: str) -> pd.DataFrame:
    """Keep event rows that occur in the first 24h of ICU stay."""
    stay_col = _get_stay_id_column(cohort)

    time_col = "intime" if "intime" in cohort.columns else "icu_intime"
    if time_col not in cohort.columns:
        return events

    map_df = cohort[[stay_col, time_col]].drop_duplicates().copy()
    map_df[time_col] = pd.to_datetime(map_df[time_col], errors="coerce")
    events[event_time_col] = pd.to_datetime(events[event_time_col], errors="coerce")

    merged = events.merge(map_df, on=stay_col, how="left")
    delta_hours = (merged[event_time_col] - merged[time_col]).dt.total_seconds() / 3600
    return merged[(delta_hours >= 0) & (delta_hours <= 24)].copy()


def _ensure_label_column(events: pd.DataFrame, dictionary: pd.DataFrame) -> pd.DataFrame:
    """Create/normalize a text label column from `label` or item dictionaries."""
    if events.empty:
        return events

    if "label" in events.columns:
        return events

    if "itemid" in events.columns and not dictionary.empty and "itemid" in dictionary.columns and "label" in dictionary.columns:
        item_map = dictionary[["itemid", "label"]].drop_duplicates()
        item_map["itemid"] = pd.to_numeric(item_map["itemid"], errors="coerce")
        events = events.copy()
        events["itemid"] = pd.to_numeric(events["itemid"], errors="coerce")
        return events.merge(item_map, on="itemid", how="left")

    return events.assign(label=np.nan)


def _aggregate_events(events: pd.DataFrame, label_col: str, value_col: str, mapping: Dict[str, str], prefix: str = "") -> pd.DataFrame:
    """Map event labels to canonical feature groups and aggregate stats."""
    if events.empty or label_col not in events.columns or value_col not in events.columns:
        return pd.DataFrame()

    stay_col = _get_stay_id_column(events)
    tmp = events[[stay_col, label_col, value_col]].copy()
    tmp[label_col] = tmp[label_col].astype(str).str.lower()
    tmp[value_col] = pd.to_numeric(tmp[value_col], errors="coerce")

    def map_label(label: str) -> str | None:
        for key, val in mapping.items():
            if key in label:
                return val
        return None

    tmp["feature_name"] = tmp[label_col].apply(map_label)
    tmp = tmp[tmp["feature_name"].notna()]
    if tmp.empty:
        return pd.DataFrame()

    agg = tmp.groupby([stay_col, "feature_name"])[value_col].agg(["mean", "min", "max"]).reset_index()
    wide = agg.pivot(index=stay_col, columns="feature_name", values=["mean", "min", "max"])
    wide.columns = [f"{prefix}{stat}_{feat}" for stat, feat in wide.columns]
    return wide.reset_index()


def _build_outcome_label(cohort: pd.DataFrame, vitals_24h: pd.DataFrame) -> pd.Series:
    """Create proxy deterioration_24h outcome using mortality/extreme vitals."""
    stay_col = _get_stay_id_column(cohort)
    label = pd.Series(0, index=cohort.index, dtype=int)

    for mortality_col in ["hospital_expire_flag", "deathtime"]:
        if mortality_col in cohort.columns:
            mort = cohort[mortality_col].notna() if mortality_col == "deathtime" else cohort[mortality_col].fillna(0).astype(int) == 1
            label = label | mort.astype(int)

    if not vitals_24h.empty:
        v = vitals_24h.set_index(stay_col)
        extreme = pd.Series(False, index=v.index)
        if "max_heart_rate" in v.columns:
            extreme |= v["max_heart_rate"] > 130
        if "min_sbp" in v.columns:
            extreme |= v["min_sbp"] < 80
        if "max_resp_rate" in v.columns:
            extreme |= v["max_resp_rate"] > 30
        if "min_spo2" in v.columns:
            extreme |= v["min_spo2"] < 88

        idx_map = cohort[stay_col]
        label = label | idx_map.map(extreme.fillna(False)).fillna(False).astype(int)

    return label.astype(int)


def build_feature_table(cohort: pd.DataFrame, tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create one row per ICU stay with engineered features and target label."""
    chartevents = tables.get("chartevents", pd.DataFrame()).copy()
    labevents = tables.get("labevents", pd.DataFrame()).copy()
    d_items = tables.get("d_items", pd.DataFrame()).copy()
    d_labitems = tables.get("d_labitems", pd.DataFrame()).copy()

    stay_col = _get_stay_id_column(cohort)
    id_cols = [c for c in ["subject_id", "hadm_id", stay_col] if c in cohort.columns]

    if not chartevents.empty:
        chart_time_col = "charttime" if "charttime" in chartevents.columns else None
        if chart_time_col:
            chartevents = _within_first_24h(chartevents, cohort, chart_time_col)
        chartevents = _ensure_label_column(chartevents, d_items)
        vital_value_col = "valuenum" if "valuenum" in chartevents.columns else "value"
        vitals_24h = _aggregate_events(chartevents, "label", vital_value_col, VITAL_MAP)
    else:
        vitals_24h = pd.DataFrame()

    if not labevents.empty:
        lab_time_col = "charttime" if "charttime" in labevents.columns else None
        if lab_time_col:
            labevents = _within_first_24h(labevents, cohort, lab_time_col)
        labevents = _ensure_label_column(labevents, d_labitems)
        lab_value_col = "valuenum" if "valuenum" in labevents.columns else "value"
        labs_24h = _aggregate_events(labevents, "label", lab_value_col, LAB_MAP, prefix="lab_")
    else:
        labs_24h = pd.DataFrame()

    features = cohort[id_cols].copy()
    if "gender" in cohort.columns:
        features["sex"] = cohort["gender"].astype(str)
    elif "sex" in cohort.columns:
        features["sex"] = cohort["sex"].astype(str)
    else:
        features["sex"] = "Unknown"

    features["age"] = pd.to_numeric(cohort["anchor_age"], errors="coerce") if "anchor_age" in cohort.columns else np.nan

    if "intime" in cohort.columns and "outtime" in cohort.columns:
        intime = pd.to_datetime(cohort["intime"], errors="coerce")
        outtime = pd.to_datetime(cohort["outtime"], errors="coerce")
        features["icu_los_hours"] = (outtime - intime).dt.total_seconds() / 3600
    else:
        features["icu_los_hours"] = np.nan

    if "diagnosis" in cohort.columns:
        diag = cohort["diagnosis"].astype(str)
        features["comorbidity_count_proxy"] = diag.str.count(";") + diag.str.count(",") + 1
    else:
        features["comorbidity_count_proxy"] = np.nan

    if not vitals_24h.empty:
        features = features.merge(vitals_24h, on=stay_col, how="left")
    if not labs_24h.empty:
        features = features.merge(labs_24h, on=stay_col, how="left")

    features["deterioration_24h"] = _build_outcome_label(cohort, vitals_24h)
    return features

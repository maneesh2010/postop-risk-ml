"""Utilities for loading and joining MIMIC-IV demo tables.

This module supports either CSV-based loading or SQLite-based loading.
It returns loaded tables that are later used for cohorting and features.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict

import pandas as pd


CSV_FILES = {
    "patients": ["patients.csv", "hosp/patients.csv"],
    "admissions": ["admissions.csv", "hosp/admissions.csv"],
    "icustays": ["icustays.csv", "icu/icustays.csv"],
    "chartevents": ["chartevents.csv", "icu/chartevents.csv"],
    "labevents": ["labevents.csv", "hosp/labevents.csv"],
    "d_items": ["d_items.csv", "icu/d_items.csv"],
    "d_labitems": ["d_labitems.csv", "hosp/d_labitems.csv"],
}


def _resolve_table_path(data_dir: Path, candidates: list[str]) -> Path | None:
    """Return the first existing file path for a table from candidate locations."""
    for rel_path in candidates:
        candidate = data_dir / rel_path
        if candidate.exists():
            return candidate
    return None


def _read_csv_tables(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Read expected MIMIC demo tables from CSV files.

    Supports both flat `data/*.csv` layout and official MIMIC-IV demo
    layout with `hosp/` and `icu/` subfolders.
    """
    tables: Dict[str, pd.DataFrame] = {}
    for table, filename_candidates in CSV_FILES.items():
        path = _resolve_table_path(data_dir, filename_candidates)
        if path:
            tables[table] = pd.read_csv(path)
            print(f"[data_loader] Loaded {table} from {path}")
        else:
            tables[table] = pd.DataFrame()
            print(f"[data_loader] Missing optional table: {table}")
    return tables


def _read_sqlite_tables(db_path: Path) -> Dict[str, pd.DataFrame]:
    """Read expected MIMIC demo tables from a SQLite database."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found at {db_path}")

    tables: Dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as conn:
        for table in CSV_FILES:
            try:
                tables[table] = pd.read_sql_query(f"SELECT * FROM {table}", conn)
            except Exception:
                tables[table] = pd.DataFrame()
    return tables


def load_mimic_tables(data_dir: Path, use_sqlite: bool = False, sqlite_path: Path | None = None) -> Dict[str, pd.DataFrame]:
    """Load MIMIC demo tables from CSV files or SQLite."""
    if use_sqlite:
        return _read_sqlite_tables(sqlite_path or (data_dir / "mimic_demo.db"))
    return _read_csv_tables(data_dir)


def build_postop_cohort(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a postoperative adult ICU cohort.

    If explicit procedure indicators are unavailable, this function uses
    surgery-like admission types as a proxy postoperative flag.
    """
    patients = tables.get("patients", pd.DataFrame()).copy()
    admissions = tables.get("admissions", pd.DataFrame()).copy()
    icustays = tables.get("icustays", pd.DataFrame()).copy()

    if icustays.empty:
        raise ValueError("icustays table is required to build the cohort")

    for df in [patients, admissions, icustays]:
        for col in ["subject_id", "hadm_id"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    cohort = icustays.merge(admissions, on=["subject_id", "hadm_id"], how="left", suffixes=("", "_adm"))
    cohort = cohort.merge(patients, on="subject_id", how="left", suffixes=("", "_pat"))

    # Adult filter using anchor_age if available.
    if "anchor_age" in cohort.columns:
        cohort = cohort[cohort["anchor_age"] >= 18]

    # Postoperative proxy using admission type/diagnosis fields.
    admission_text_cols = [c for c in ["admission_type", "admission_location", "diagnosis"] if c in cohort.columns]
    if admission_text_cols:
        joined_text = cohort[admission_text_cols].astype(str).agg(" ".join, axis=1).str.lower()
        surgery_terms = "surg|operative|post-op|postop"
        cohort["postop_flag"] = joined_text.str.contains(surgery_terms, regex=True).astype(int)
    else:
        cohort["postop_flag"] = 1

    cohort = cohort[cohort["postop_flag"] == 1].copy()
    cohort = cohort.drop_duplicates(subset=[c for c in ["subject_id", "hadm_id", "stay_id", "icustay_id"] if c in cohort.columns])
    return cohort.reset_index(drop=True)

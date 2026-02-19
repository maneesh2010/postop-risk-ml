"""Configuration settings for the postoperative deterioration pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Central configuration object used across scripts."""

    random_seed: int = 42
    data_dir: Path = Path("data")
    output_dir: Path = Path("artifacts")
    use_sqlite: bool = False
    sqlite_path: Path = Path("data/mimic_demo.db")


DEFAULT_CONFIG = Config()

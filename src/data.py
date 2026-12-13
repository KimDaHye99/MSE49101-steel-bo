"""Data loading and preprocessing for the steel_strength pool (MSE49101)."""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from matminer.datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration from config.yaml."""
    path = Path(config_path) if config_path is not None else ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_steel_pool(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load steel_strength via matminer, save raw CSV, clean pool, and sanity-check.

    Never falls back to synthetic data. Raises on schema or missing-value violations.
    """
    ds = cfg["dataset"]
    raw_path = ROOT / ds["raw_path"]
    processed_path = ROOT / ds["processed_path"]

    df_raw = load_dataset(ds["name"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(raw_path, index=False, encoding="utf-8")

    n_raw = len(df_raw)
    target_col = ds["target_col"]
    constr_col = ds["constraint_col"]
    feature_cols = list(ds["feature_cols"])
    id_col = ds["id_col"]

    required_cols = [id_col, *feature_cols, target_col, constr_col]
    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    n_missing_constr = int(df_raw[constr_col].isna().sum())
    df_pool = df_raw[required_cols].copy()
    if ds.get("drop_missing_constraint", True):
        df_pool = df_pool.dropna(subset=[constr_col]).reset_index(drop=True)

    # Strict sanity checks
    n_pool = len(df_pool)
    n_dups = int(df_pool[id_col].duplicated().sum())
    n_nans = int(df_pool.isna().sum().sum())
    assert n_raw == 312, f"Expected 312 raw rows, got {n_raw}"
    assert n_dups == 0, f"Found {n_dups} duplicate formulas"
    assert n_nans == 0, f"Found {n_nans} missing values after cleaning"

    df_pool.to_csv(processed_path, index=False, encoding="utf-8")

    thr = float(ds["constraint_threshold"])
    feas_mask = df_pool[constr_col] >= thr
    n_feas = int(feas_mask.sum())
    best_feas = float(df_pool.loc[feas_mask, target_col].max())
    best_overall = float(df_pool[target_col].max())

    print(f"Raw steel_strength rows: {n_raw} (missing {constr_col}: {n_missing_constr})")
    print(f"Processed pool rows: {n_pool} | Features: {len(feature_cols)} | Missing: {n_nans} | Duplicates: {n_dups}")
    print(
        f"Sanity check (elongation >= {thr:.1f}%): "
        f"feasible={n_feas}/{n_pool} ({100.0 * n_feas / n_pool:.1f}%), "
        f"best feasible YS={best_feas:.1f} MPa vs overall max YS={best_overall:.1f} MPa"
    )
    return df_pool


def load_processed_pool(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the cleaned candidate pool CSV, preparing it first if absent."""
    processed_path = ROOT / cfg["dataset"]["processed_path"]
    if not processed_path.exists():
        return prepare_steel_pool(cfg)
    df = pd.read_csv(processed_path)
    assert len(df) > 0 and int(df.isna().sum().sum()) == 0
    return df

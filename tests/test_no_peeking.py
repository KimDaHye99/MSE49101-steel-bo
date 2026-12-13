"""Automated no-peeking and pool-integrity tests (MSE49101 Checklist A2, A6)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from src.bo import run_campaign
from src.data import load_config, load_processed_pool
from src.oracle import HiddenLabelOracle


def test_pool_size_and_cleanliness() -> None:
    """Verify cleaned steel_strength pool has 303 rows, 13 features, and no NaNs."""
    cfg = load_config()
    df = load_processed_pool(cfg)
    ds = cfg["dataset"]

    assert len(df) == 303, f"Expected 303 cleaned steels, got {len(df)}"
    assert len(ds["feature_cols"]) == 13
    assert int(df.isna().sum().sum()) == 0
    assert int(df[ds["id_col"]].duplicated().sum()) == 0
    assert cfg["bo"]["budget"] <= int(0.10 * len(df)), "Budget violates 10% pool rule."


def test_oracle_enforces_budget_and_no_duplicate_queries() -> None:
    """Oracle must block duplicate queries and queries beyond budget."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=20)
    c = rng.uniform(0, 20, size=20)
    formulas = [f"Steel_{i}" for i in range(20)]

    oracle = HiddenLabelOracle(X, y, c, formulas, constraint_threshold=10.0, budget=3)
    assert oracle.n_queried == 0
    assert oracle.remaining_budget == 3

    oracle.query(0)
    with pytest.raises(ValueError, match="already been queried"):
        oracle.query(0)

    oracle.query(1)
    oracle.query(2)
    assert oracle.remaining_budget == 0
    with pytest.raises(RuntimeError, match="exhausted"):
        oracle.query(3)


def test_no_peeking_unqueried_labels_cannot_affect_bo() -> None:
    """Scrambling all unqueried labels must yield the exact same query trajectory."""
    cfg = load_config()
    df = load_processed_pool(cfg)
    ds = cfg["dataset"]

    X = df[ds["feature_cols"]].to_numpy(dtype=float)
    y_true = df[ds["target_col"]].to_numpy(dtype=float)
    c_true = df[ds["constraint_col"]].to_numpy(dtype=float)
    formulas = df[ds["id_col"]].astype(str).tolist()
    thr = float(ds["constraint_threshold"])

    # Run a short 10-query cEI campaign on true labels
    oracle_true = HiddenLabelOracle(X, y_true, c_true, formulas, constraint_threshold=thr, budget=10)
    hist_true = run_campaign(oracle_true, method="cei", n_init=5, seed=0, n_restarts=1)
    queried = set(oracle_true.queried_indices)
    assert len(queried) == 10

    # Corrupt EVERY unqueried label to extreme values
    y_scrambled = y_true.copy()
    c_scrambled = c_true.copy()
    for i in range(len(df)):
        if i not in queried:
            y_scrambled[i] = 999_999.0
            c_scrambled[i] = -999.0

    oracle_scrambled = HiddenLabelOracle(
        X, y_scrambled, c_scrambled, formulas, constraint_threshold=thr, budget=10
    )
    hist_scrambled = run_campaign(oracle_scrambled, method="cei", n_init=5, seed=0, n_restarts=1)

    assert [r.idx for r in hist_true] == [r.idx for r in hist_scrambled], (
        "BO trajectory changed when unqueried labels were modified — label leakage detected!"
    )

"""Repository setup and course-invariant checks (MSE49101)."""

from pathlib import Path
import subprocess
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_config_invariants() -> None:
    """Verify config.yaml enforces budget cap, seeds, and random baseline."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())

    bo = cfg["bo"]
    assert 1 <= bo["budget"] <= 150, "Budget must not exceed 150 queries."
    assert 1 <= bo["n_init"] < bo["budget"], "n_init must be smaller than budget."
    assert "random" in bo["methods"], "Random baseline is required (Checklist A6)."
    assert bo["standardize_in_loop"] is True, "Feature scaling must happen in-loop."

    seeds = cfg["seeds"]
    assert len(seeds) >= 5 and len(set(seeds)) == len(seeds), "Seeds must be unique."


def test_secrets_and_raw_data_ignored_by_git() -> None:
    """Ensure .env and data/raw/ are ignored by git (W09-1 Step 7)."""
    for rel in [".env", "data/raw/dummy.csv"]:
        res = subprocess.run(
            ["git", "check-ignore", rel],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{rel} must be ignored by .gitignore."

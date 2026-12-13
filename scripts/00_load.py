"""Step 8 smoke test: load matbench_expt_gap, save raw CSV, and plot histogram.

Usage:
    conda activate mi
    python scripts/00_load.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matminer.datasets import load_dataset

plt.rcParams.update({"font.size": 14})

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "matbench_expt_gap.csv"
FIG_PNG = ROOT / "figures" / "gap_hist.png"
FIG_SVG = ROOT / "figures" / "gap_hist.svg"


def main() -> None:
    df = load_dataset("matbench_expt_gap")

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)

    # Required row count, columns, and sanity checks
    n_rows = len(df)
    cols = list(df.columns)
    n_missing = int(df.isna().sum().sum())
    gaps = df["gap expt"]
    n_metals = int((gaps == 0).sum())

    print(f"Saved raw dataset to: {RAW_PATH}")
    print(f"Row count: {n_rows:,}")
    print(f"Columns: {cols}")
    print(
        f"Sanity checks | missing={n_missing}, "
        f"min={gaps.min():.3f} eV, median={gaps.median():.3f} eV, max={gaps.max():.3f} eV, "
        f"metals (Eg=0)={n_metals:,} ({100.0 * n_metals / n_rows:.1f}%)"
    )

    assert n_rows == 4604, f"Expected 4,604 rows, got {n_rows}"
    assert cols == ["composition", "gap expt"], f"Unexpected columns: {cols}"
    assert n_missing == 0, f"Unexpected missing values: {n_missing}"

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hist(gaps, bins=40, color="#1f5a99", edgecolor="#0d2b4c", linewidth=1.0)
    ax.axvline(
        gaps.median(),
        color="#d95f02",
        linestyle="--",
        linewidth=2.5,
        label=f"Median ({gaps.median():.2f} eV)",
    )
    ax.set_xlabel("Experimental Band Gap (eV)", fontweight="bold")
    ax.set_ylabel("Number of Compounds", fontweight="bold")
    ax.grid(False)
    ax.legend(frameon=False)

    plt.tight_layout()
    plt.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    plt.savefig(FIG_SVG, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figures: {FIG_PNG} and {FIG_SVG}")


if __name__ == "__main__":
    main()

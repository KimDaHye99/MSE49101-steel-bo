"""Step 1: Prepare the cleaned steel_strength pool and plot strength-ductility tradeoff.

Usage (in VS Code terminal with conda env `mi`):
    python scripts/01_prepare_data.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

from src.data import load_config, prepare_steel_pool

plt.rcParams.update({"font.size": 14})


def plot_dataset_tradeoff(df, target_col: str, constr_col: str, thr: float, out_dir: Path) -> None:
    """Save Yield Strength vs. Elongation scatter highlighting feasibility threshold."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feas = df[constr_col] >= thr

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        df.loc[~feas, constr_col],
        df.loc[~feas, target_col],
        color="#d95f02",
        alpha=0.75,
        s=42,
        label=f"Infeasible (< {thr:.0f}%)",
    )
    ax.scatter(
        df.loc[feas, constr_col],
        df.loc[feas, target_col],
        color="#1f5a99",
        alpha=0.75,
        s=42,
        label=f"Feasible (>= {thr:.0f}%)",
    )
    ax.axvline(thr, color="#333333", linestyle="--", linewidth=2.5, label=f"Threshold ({thr:.0f}%)")

    best_idx = df.loc[feas, target_col].idxmax()
    ax.scatter(
        [df.loc[best_idx, constr_col]],
        [df.loc[best_idx, target_col]],
        color="#1b9e77",
        edgecolor="black",
        linewidth=1.5,
        s=150,
        marker="*",
        zorder=5,
        label=f"Best feasible ({df.loc[best_idx, target_col]:.0f} MPa)",
    )

    ax.set_xlabel("Elongation (%)", fontweight="bold")
    ax.set_ylabel("Yield Strength (MPa)", fontweight="bold")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper right", fontsize=11)

    plt.tight_layout()
    png_path = out_dir / "fig1_dataset_tradeoff.png"
    svg_path = out_dir / "fig1_dataset_tradeoff.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures: {png_path} and {svg_path}")


def main() -> None:
    cfg = load_config()
    df_pool = prepare_steel_pool(cfg)
    ds = cfg["dataset"]
    plot_dataset_tradeoff(
        df=df_pool,
        target_col=ds["target_col"],
        constr_col=ds["constraint_col"],
        thr=float(ds["constraint_threshold"]),
        out_dir=ROOT / cfg["outputs"]["figures_dir"],
    )


if __name__ == "__main__":
    main()

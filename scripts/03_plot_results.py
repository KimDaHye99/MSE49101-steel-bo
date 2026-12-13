"""Step 3: Generate publication-quality figures (.png + .svg) from BO results.

Strictly follows .agents/rules/plot-standards.md:
- font.size = 14, figsize = (6, 5), linewidth = 2.5
- ax.grid(False), ax.legend(frameon=False), bold axis labels
- Save both .png (300 dpi) and .svg with bbox_inches="tight"

Usage (in VS Code terminal with conda env `mi`):
    python scripts/03_plot_results.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_config, load_processed_pool

plt.rcParams.update({"font.size": 14})

METHOD_LABELS = {
    "random": "Random",
    "greedy_mean": "Greedy Mean",
    "ei": "EI (Unconstrained)",
    "cei": "cEI (Constrained)",
    "cucb": "cUCB (β=2)",
}

METHOD_COLORS = {
    "random": "#666666",
    "greedy_mean": "#e6ab02",
    "ei": "#d95f02",
    "cei": "#1f5a99",
    "cucb": "#1b9e77",
}


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    plt.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path.name} & {svg_path.name}")


def plot_best_so_far(curves: pd.DataFrame, pool_best: float, n_init: int, out_dir: Path) -> None:
    """Figure 2: Best feasible yield strength vs. query count (mean +/- 1 std)."""
    fig, ax = plt.subplots(figsize=(6, 5))

    for method in ["random", "greedy_mean", "ei", "cei", "cucb"]:
        sub = curves[curves["method"] == method]
        if sub.empty:
            continue
        piv = sub.pivot(index="seed", columns="step", values="best_feasible_so_far")
        steps = piv.columns.to_numpy()
        mean = piv.mean(axis=0).to_numpy()
        std = piv.std(axis=0, ddof=1).to_numpy()
        color = METHOD_COLORS[method]
        ls = "--" if method == "random" else "-"

        ax.plot(steps, mean, label=METHOD_LABELS[method], color=color, linestyle=ls, linewidth=2.5)
        if method in ("random", "cei"):
            ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.16)

    ax.axvline(n_init, color="#999999", linestyle=":", linewidth=1.8)
    ax.axhline(pool_best, color="#111111", linestyle="-.", linewidth=1.5, label=f"Pool optimum ({pool_best:.0f} MPa)")

    ax.set_xlabel("Number of Queries", fontweight="bold")
    ax.set_ylabel("Best Feasible Yield Strength (MPa)", fontweight="bold")
    ax.set_xlim(1, int(curves["step"].max()))
    ax.grid(False)
    ax.legend(frameon=False, loc="lower right", fontsize=11)

    save_both(fig, out_dir, "fig2_best_so_far")


def plot_infeasible_queries(summary: pd.DataFrame, out_dir: Path) -> None:
    """Figure 3: Infeasible queries consumed out of 30 (mean +/- 1 std)."""
    order = ["random", "ei", "greedy_mean", "cei", "cucb"]
    sub = summary.set_index("method").loc[[m for m in order if m in summary["method"].values]].reset_index()

    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(len(sub))
    colors = [METHOD_COLORS[m] for m in sub["method"]]
    labels = [METHOD_LABELS[m].replace(" (", "\n(").replace("Greedy Mean", "Greedy\nMean") for m in sub["method"]]

    ax.bar(
        x,
        sub["infeasible_mean"],
        yerr=sub["infeasible_std"],
        capsize=5,
        color=colors,
        edgecolor="#222222",
        linewidth=1.5,
        error_kw={"elinewidth": 2.0, "ecolor": "#222222"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlabel("Acquisition Method", fontweight="bold")
    ax.set_ylabel("Infeasible Queries (out of 30)", fontweight="bold")
    ax.grid(False)

    save_both(fig, out_dir, "fig3_infeasible_queries")


def plot_stall_analysis(curves: pd.DataFrame, thr: float, n_init: int, out_dir: Path) -> None:
    """Figure 4 (Checklist A8): Show where the loop stalled/failed with evidence."""
    cei = curves[curves["method"] == "cei"]
    ei = curves[curves["method"] == "ei"]

    # Pick the worst-performing cEI seed (lowest final best feasible) and median cEI seed
    final_cei = cei.sort_values("step").groupby("seed")["best_feasible_so_far"].last()
    worst_seed = int(final_cei.idxmin())
    median_val = float(final_cei.median())
    median_seed = int((final_cei - median_val).abs().idxmin())

    # Pick the worst unconstrained EI seed (most infeasible queries)
    ei_infeas = ei.groupby("seed")["feasible"].apply(lambda s: int((~s).sum()))
    worst_ei_seed = int(ei_infeas.idxmax())

    sub_worst = cei[cei["seed"] == worst_seed].sort_values("step")
    sub_med = cei[cei["seed"] == median_seed].sort_values("step")
    sub_ei = ei[ei["seed"] == worst_ei_seed].sort_values("step")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        sub_med["step"],
        sub_med["best_feasible_so_far"],
        color="#1f5a99",
        linewidth=2.5,
        label=f"cEI median (seed {median_seed})",
    )
    ax.plot(
        sub_worst["step"],
        sub_worst["best_feasible_so_far"],
        color="#1b9e77",
        linestyle="--",
        linewidth=2.5,
        label=f"cEI stalled (seed {worst_seed})",
    )
    ax.plot(
        sub_ei["step"],
        sub_ei["best_feasible_so_far"],
        color="#d95f02",
        linestyle=":",
        linewidth=2.5,
        label=f"EI unconstrained (seed {worst_ei_seed})",
    )

    # Mark infeasible queries made by the unconstrained EI seed
    infeas_pts = sub_ei[~sub_ei["feasible"]]
    ax.scatter(
        infeas_pts["step"],
        infeas_pts["best_feasible_so_far"],
        color="#d95f02",
        marker="x",
        s=70,
        linewidths=2.0,
        zorder=5,
        label=f"EI infeasible query (n={len(infeas_pts)})",
    )

    ax.axvline(n_init, color="#999999", linestyle=":", linewidth=1.8)
    ax.set_xlabel("Number of Queries", fontweight="bold")
    ax.set_ylabel("Best Feasible Yield Strength (MPa)", fontweight="bold")
    ax.set_xlim(1, int(curves["step"].max()))
    ax.grid(False)
    ax.legend(frameon=False, loc="lower right", fontsize=10.5)

    save_both(fig, out_dir, "fig4_stall_analysis")

    # Print diagnostic numbers for Checklist A8 explanation
    last_imp_step = int(
        sub_worst.loc[
            sub_worst["best_feasible_so_far"] == sub_worst["best_feasible_so_far"].iloc[-1],
            "step",
        ].iloc[0]
    )
    print(
        f"A8 Stall Diagnostic | cEI worst seed={worst_seed}: "
        f"final={sub_worst['best_feasible_so_far'].iloc[-1]:.1f} MPa, "
        f"stalled from step {last_imp_step}..30, infeasible={int((~sub_worst['feasible']).sum())}"
    )
    print(
        f"A8 Failure Diagnostic | EI worst seed={worst_ei_seed}: "
        f"final={sub_ei['best_feasible_so_far'].iloc[-1]:.1f} MPa, "
        f"infeasible queries={len(infeas_pts)}/30 (elongation < {thr:.0f}%)"
    )


def plot_threshold_sensitivity(sens_df: pd.DataFrame, out_dir: Path) -> None:
    """Figure 5: Best feasible yield strength across 5%, 10%, 15% ductility thresholds."""
    thresholds = sorted(sens_df["threshold"].unique())
    methods = ["random", "ei", "cei"]
    x = np.arange(len(thresholds))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6, 5))
    for i, method in enumerate(methods):
        sub = sens_df[sens_df["method"] == method].set_index("threshold").loc[thresholds]
        ax.bar(
            x + (i - 1) * width,
            sub["best_feasible_mean_MPa"],
            width=width,
            yerr=sub["best_feasible_std_MPa"],
            capsize=4,
            color=METHOD_COLORS[method],
            edgecolor="#222222",
            linewidth=1.2,
            label=METHOD_LABELS[method],
            error_kw={"elinewidth": 1.6, "ecolor": "#222222"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f">= {t:.0f}%" for t in thresholds])
    ax.set_xlabel("Elongation Constraint Threshold", fontweight="bold")
    ax.set_ylabel("Best Feasible Yield Strength (MPa)", fontweight="bold")
    ax.set_ylim(1150, 2680)
    ax.grid(False)
    ax.legend(frameon=False, loc="upper right", fontsize=11)

    save_both(fig, out_dir, "fig5_threshold_sensitivity")


def main() -> None:
    cfg = load_config()
    df_pool = load_processed_pool(cfg)
    ds = cfg["dataset"]
    bo = cfg["bo"]
    out = cfg["outputs"]

    curves = pd.read_csv(ROOT / out["curves_csv"])
    summary = pd.read_csv(ROOT / out["summary_csv"])
    sens_df = pd.read_csv(ROOT / out["threshold_summary_csv"])
    fig_dir = ROOT / out["figures_dir"]

    thr = float(ds["constraint_threshold"])
    pool_best = float(df_pool.loc[df_pool[ds["constraint_col"]] >= thr, ds["target_col"]].max())

    print(
        f"Loaded curves ({len(curves):,} rows), summary ({len(summary)} rows), "
        f"sensitivity ({len(sens_df)} rows)."
    )
    plot_best_so_far(curves, pool_best=pool_best, n_init=int(bo["n_init"]), out_dir=fig_dir)
    plot_infeasible_queries(summary, out_dir=fig_dir)
    plot_stall_analysis(curves, thr=thr, n_init=int(bo["n_init"]), out_dir=fig_dir)
    plot_threshold_sensitivity(sens_df, out_dir=fig_dir)


if __name__ == "__main__":
    main()

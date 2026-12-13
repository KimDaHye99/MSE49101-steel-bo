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

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.bo import expected_improvement, fit_gp, probability_of_feasibility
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

        label_txt = METHOD_LABELS[method]
        if method == "random":
            label_txt = "Random (±1σ)"
        elif method == "cei":
            label_txt = "cEI (±1σ)"
        ax.plot(steps, mean, label=label_txt, color=color, linestyle=ls, linewidth=2.5)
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
    order = ["random", "greedy_mean", "ei", "cei", "cucb"]
    sub = summary.set_index("method").loc[[m for m in order if m in summary["method"].values]].reset_index()

    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(len(sub))
    colors = [METHOD_COLORS[m] for m in sub["method"]]
    labels = [
        {
            "random": "Random",
            "greedy_mean": "Greedy\nMean",
            "ei": "EI\n(Unconstr.)",
            "cei": "cEI\n(Constr.)",
            "cucb": "cUCB\n(β=2)",
        }[m]
        for m in sub["method"]
    ]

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
    ax.set_title("(a)", loc="left", fontsize=14, fontweight="bold", pad=6)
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
    ax.set_xlim(1, int(curves["step"].max()) + 0.8)
    ax.set_title("(a)", loc="left", fontsize=14, fontweight="bold", pad=6)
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
    ax.set_xticklabels([f"≥ {t:.0f}%" for t in thresholds])
    ax.set_xlabel("Elongation Constraint Threshold", fontweight="bold")
    ax.set_ylabel("Best Feasible Yield Strength (MPa)", fontweight="bold")
    ax.set_ylim(1150, 2680)
    ax.set_title("(b)", loc="left", fontsize=14, fontweight="bold", pad=6)
    ax.grid(False)
    ax.legend(frameon=False, loc="upper right", fontsize=11)

    save_both(fig, out_dir, "fig5_threshold_sensitivity")


def plot_start_points(
    df_pool: pd.DataFrame,
    curves: pd.DataFrame,
    ds: dict,
    thr: float,
    n_init: int,
    out_dir: Path,
) -> None:
    """Figure S1 (Step 1: Start): 5 shared starting steels revealed out of 303 hidden candidates."""
    seed_demo = 2
    sub = curves[(curves["method"] == "cei") & (curves["seed"] == seed_demo)].sort_values("step")
    init_idx = sub[sub["step"] <= n_init]["idx"].to_numpy(dtype=int)
    mask_init = np.isin(np.arange(len(df_pool)), init_idx)

    el = df_pool[ds["constraint_col"]].to_numpy(dtype=float)
    ys = df_pool[ds["target_col"]].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        el[~mask_init],
        ys[~mask_init],
        color="#c8cfd8",
        alpha=0.75,
        s=38,
        label=f"Hidden pool ({len(df_pool) - n_init} unqueried)",
    )
    ax.scatter(
        el[mask_init],
        ys[mask_init],
        color="#1f5a99",
        edgecolor="#111111",
        linewidth=1.5,
        marker="*",
        s=220,
        zorder=5,
        label=f"5 shared starts (seed {seed_demo})",
    )
    ax.axvline(thr, color="#333333", linestyle="--", linewidth=2.5, label=f"Threshold (≥ {thr:.0f}%)")

    ax.set_xlabel("Elongation (%)", fontweight="bold")
    ax.set_ylabel("Yield Strength (MPa)", fontweight="bold")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper right", fontsize=11)

    save_both(fig, out_dir, "fig_s1_start")


def plot_acquisition_snapshot(
    df_pool: pd.DataFrame,
    curves: pd.DataFrame,
    ds: dict,
    thr: float,
    out_dir: Path,
) -> None:
    """Figure S3 (Step 3: Acquisition): Real EI vs P(Elong >= 5%) decision snapshot (seed 10, step 12)."""
    seed_demo = 10
    step_demo = 12
    sub = curves[(curves["method"] == "cei") & (curves["seed"] == seed_demo)].sort_values("step")
    obs_idx = sub[sub["step"] < step_demo]["idx"].to_numpy(dtype=int)
    unq = np.array([i for i in range(len(df_pool)) if i not in set(obs_idx)], dtype=int)

    X = df_pool[ds["feature_cols"]].to_numpy(dtype=float)
    y = df_pool[ds["target_col"]].to_numpy(dtype=float)
    c = df_pool[ds["constraint_col"]].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_obs = scaler.fit_transform(X[obs_idx])
    X_cand = scaler.transform(X[unq])
    y_obs, c_obs = y[obs_idx], c[obs_idx]

    gp_y = fit_gp(X_obs, y_obs, seed=seed_demo * 100 + (step_demo - 5), n_restarts=2)
    gp_c = fit_gp(X_obs, c_obs, seed=seed_demo * 100 + (step_demo - 5) + 10_000, n_restarts=2)
    mu_y, std_y = gp_y.predict(X_cand, return_std=True)
    mu_c, std_c = gp_c.predict(X_cand, return_std=True)

    pf = probability_of_feasibility(mu_c, std_c, thr)
    ei = expected_improvement(mu_y, std_y, float(np.max(y_obs[c_obs >= thr])), xi=0.01)
    cei = ei * pf

    i_ei = int(np.argmax(ei))
    i_cei = int(np.argmax(cei))

    fig, ax = plt.subplots(figsize=(6, 5))

    # Iso-contours of cEI = EI * P(feasible)
    p_grid = np.linspace(0.05, 1.0, 200)
    ei_max = max(float(np.max(ei)) * 1.18, 22.0)
    for level in [4.0, 8.0, 12.0]:
        ei_curve = level / p_grid
        mask = ei_curve <= ei_max
        ax.plot(p_grid[mask], ei_curve[mask], color="#cccccc", linestyle="--", linewidth=1.4, zorder=1)

    ax.scatter(pf, ei, color="#9aa7b8", alpha=0.65, s=36, zorder=2, label=f"Unqueried steels (n={len(unq)})")
    ax.scatter(
        [pf[i_ei]],
        [ei[i_ei]],
        color="#d95f02",
        edgecolor="#111111",
        linewidth=1.5,
        marker="D",
        s=110,
        zorder=5,
        label=f"EI pick (P={pf[i_ei]:.2f}, true {c[unq[i_ei]]:.0f}%, infeas.)",
    )
    ax.scatter(
        [pf[i_cei]],
        [ei[i_cei]],
        color="#1f5a99",
        edgecolor="#111111",
        linewidth=1.5,
        marker="*",
        s=220,
        zorder=6,
        label=f"cEI pick (P={pf[i_cei]:.2f}, true {c[unq[i_cei]]:.0f}%, feas.)",
    )

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.8, ei_max)
    ax.set_xlabel("Predicted Feasibility Probability, P(Elong ≥ 5%)", fontweight="bold")
    ax.set_ylabel("Expected Improvement, EI (MPa)", fontweight="bold")
    ax.grid(False)
    ax.legend(frameon=False, loc="lower left", fontsize=10.5)

    save_both(fig, out_dir, "fig_s3_acquisition")
    print(
        f"Acquisition Snapshot (seed {seed_demo}, step {step_demo}) | "
        f"EI pick: EI={ei[i_ei]:.1f}, P={pf[i_ei]:.2f}, true_el={c[unq[i_ei]]:.1f}% | "
        f"cEI pick: EI={ei[i_cei]:.1f}, P={pf[i_cei]:.2f}, true_el={c[unq[i_cei]]:.1f}%"
    )


def plot_bo_workflow(n_pool: int, budget: int, n_init: int, thr: float, out_dir: Path) -> None:
    """Figure 0a (Step 4: Query Loop): Minimal keyword-only retrospective BO diagram."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlim(-0.4, 10.6)
    ax.set_ylim(0.0, 10.4)
    ax.axis("off")

    boxes = [
        (4.8, 9.2, 8.4, 1.22, "#0b1f44", "#ffffff", f"1. Initial Sampling ({n_init})"),
        (4.8, 7.15, 8.4, 1.22, "#e8f0f8", "#0b1f44", "2. In-Loop Scaling + 2 GPs"),
        (4.8, 5.10, 8.4, 1.22, "#d9efe8", "#0b5d44", "3. Acquisition (cEI / cUCB)"),
        (4.8, 3.05, 8.4, 1.22, "#fcece3", "#9c3d00", "4. Hidden Oracle Query (1)"),
        (4.8, 1.00, 8.4, 1.22, "#f2f4f7", "#0b1f44", f"5. Update Both GPs (×{budget})"),
    ]

    for cx, cy, w, h, fc, tc, label in boxes:
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.25",
            facecolor=fc,
            edgecolor="#0b1f44",
            linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.text(
            cx,
            cy,
            label,
            ha="center",
            va="center",
            fontsize=13.0,
            fontweight="bold",
            color=tc,
        )

    arrow_ys = [(8.47, 7.88), (6.42, 5.83), (4.37, 3.78), (2.32, 1.73)]
    for y_top, y_bot in arrow_ys:
        ax.annotate(
            "",
            xy=(4.8, y_bot),
            xytext=(4.8, y_top),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", lw=2.5, color="#0b1f44"),
        )

    # Feedback loop arrow from Step 5 (Update Both GPs) back to Step 2 (In-Loop Scaling + 2 GPs)
    ax.annotate(
        "",
        xy=(9.25, 7.15),
        xytext=(9.25, 1.00),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.45",
            lw=2.5,
            color="#9c3d00",
            connectionstyle="arc3,rad=0.24",
        ),
    )

    save_both(fig, out_dir, "fig0a_bo_workflow")


def plot_gp_parity(
    df_pool: pd.DataFrame,
    curves: pd.DataFrame,
    ds: dict,
    thr: float,
    out_dir: Path,
) -> None:
    """Figure 0b (Square 5x5): 5-fold CV GP parity plot with +/- 1 sigma error bars."""
    X = df_pool[ds["feature_cols"]].to_numpy(dtype=float)
    y = df_pool[ds["target_col"]].to_numpy(dtype=float)
    c = df_pool[ds["constraint_col"]].to_numpy(dtype=float)

    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    mu_cv = np.zeros_like(y)
    std_cv = np.zeros_like(y)

    for fold_idx, (train_i, test_i) in enumerate(kf.split(X)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_i])
        X_te = scaler.transform(X[test_i])
        gp_y = fit_gp(X_tr, y[train_i], seed=fold_idx, n_restarts=2)
        mu_cv[test_i], std_cv[test_i] = gp_y.predict(X_te, return_std=True)

    r2 = float(r2_score(y, mu_cv))
    rmse = float(np.sqrt(np.mean((y - mu_cv) ** 2)))
    within_1s = float(np.mean(np.abs(y - mu_cv) <= std_cv)) * 100.0

    fig, ax = plt.subplots(figsize=(5, 5))
    feas = c >= thr

    ax.errorbar(
        y[feas],
        mu_cv[feas],
        yerr=std_cv[feas],
        fmt="o",
        color="#1f5a99",
        ecolor="#9ecae1",
        elinewidth=1.1,
        markersize=5,
        alpha=0.8,
        label=f"Feasible (≥ {thr:.0f}%)",
    )
    ax.errorbar(
        y[~feas],
        mu_cv[~feas],
        yerr=std_cv[~feas],
        fmt="s",
        color="#d95f02",
        ecolor="#fdae6b",
        elinewidth=1.1,
        markersize=5,
        alpha=0.85,
        label=f"Infeasible (< {thr:.0f}%)",
    )

    lo, hi = 950, 2820
    ax.plot(
        [lo, hi],
        [lo, hi],
        color="#222222",
        linestyle="--",
        linewidth=2.5,
        label=f"5-fold CV: R²={r2:.2f}, RMSE={rmse:.0f} MPa",
    )
    ax.plot([], [], " ", label=f"±1σ coverage: {within_1s:.0f}%")

    ax.set_xlim(950, 2650)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("True Yield Strength (MPa)", fontweight="bold")
    ax.set_ylabel("GP Predicted Yield Strength (MPa)", fontweight="bold")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left", fontsize=10.0)

    save_both(fig, out_dir, "fig0b_gp_parity")
    print(f"GP 5-fold CV Parity (n=303): R2={r2:.3f}, RMSE={rmse:.1f} MPa, 1-sigma coverage={within_1s:.1f}%")


def plot_hit_rate_and_af(summary: pd.DataFrame, out_dir: Path) -> None:
    """Figure 3b: Top-5% feasible hit rate (%) with Acceleration Factor (AF) vs. Random."""
    order = ["random", "greedy_mean", "ei", "cei", "cucb"]
    sub = summary.set_index("method").loc[[m for m in order if m in summary["method"].values]].reset_index()

    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(len(sub))
    colors = [METHOD_COLORS[m] for m in sub["method"]]
    labels = [
        {
            "random": "Random",
            "greedy_mean": "Greedy\nMean",
            "ei": "EI\n(Unconstr.)",
            "cei": "cEI\n(Constr.)",
            "cucb": "cUCB\n(β=2)",
        }[m]
        for m in sub["method"]
    ]
    hit_pct = sub["top5pct_hit_rate"].to_numpy() * 100.0
    afs = sub["af_vs_random"].to_numpy()

    bars = ax.bar(
        x,
        hit_pct,
        color=colors,
        edgecolor="#222222",
        linewidth=1.5,
    )
    for bar, pct, af in zip(bars, hit_pct, afs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            pct + 2.5,
            f"{pct:.0f}%\n{af:.2f}× AF",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#111111",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 120)
    ax.set_xlabel("Acquisition Method", fontweight="bold")
    ax.set_ylabel("Top-5% Feasible Hit Rate (%)", fontweight="bold")
    ax.set_title("(b)", loc="left", fontsize=14, fontweight="bold", pad=6)
    ax.grid(False)

    save_both(fig, out_dir, "fig3b_hit_rate_af")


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
    plot_start_points(df_pool=df_pool, curves=curves, ds=ds, thr=thr, n_init=int(bo["n_init"]), out_dir=fig_dir)
    plot_acquisition_snapshot(df_pool=df_pool, curves=curves, ds=ds, thr=thr, out_dir=fig_dir)
    plot_bo_workflow(
        n_pool=len(df_pool),
        budget=int(bo["budget"]),
        n_init=int(bo["n_init"]),
        thr=thr,
        out_dir=fig_dir,
    )
    plot_gp_parity(df_pool=df_pool, curves=curves, ds=ds, thr=thr, out_dir=fig_dir)
    plot_best_so_far(curves, pool_best=pool_best, n_init=int(bo["n_init"]), out_dir=fig_dir)
    plot_infeasible_queries(summary, out_dir=fig_dir)
    plot_hit_rate_and_af(summary, out_dir=fig_dir)
    plot_stall_analysis(curves, thr=thr, n_init=int(bo["n_init"]), out_dir=fig_dir)
    plot_threshold_sensitivity(sens_df, out_dir=fig_dir)


if __name__ == "__main__":
    main()

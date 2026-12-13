"""Step 2: Run 20-seed retrospective BO benchmark on steel_strength.

Compares random baseline, greedy_mean, unconstrained EI, constrained EI (cEI),
and constrained UCB (cUCB) on identical pool, budget (30), and starting points (5).
Also runs threshold sensitivity (5%, 10%, 15% elongation).

Usage (in VS Code terminal with conda env `mi`):
    python scripts/02_run_bo.py
"""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.bo import run_campaign
from src.data import load_config, load_processed_pool
from src.oracle import HiddenLabelOracle


def summarize_runs(
    curves_df: pd.DataFrame,
    top_target: float,
    budget: int,
) -> pd.DataFrame:
    """Compute per-method summary metrics (mean +/- std over seeds and AF)."""
    rows = []
    # First compute per-seed metrics
    seed_metrics = []
    for (method, seed), grp in curves_df.groupby(["method", "seed"], sort=False):
        grp = grp.sort_values("step")
        final_best = float(grp["best_feasible_so_far"].iloc[-1])
        n_infeas = int((~grp["feasible"]).sum())
        hit_rows = grp[grp["best_feasible_so_far"] >= top_target]
        hit = len(hit_rows) > 0
        q_to_hit = int(hit_rows["step"].iloc[0]) if hit else budget
        seed_metrics.append(
            {
                "method": method,
                "seed": seed,
                "final_best_feasible_MPa": final_best,
                "infeasible_queries": n_infeas,
                "hit_top5pct": float(hit),
                "queries_to_top5pct": float(q_to_hit),
            }
        )
    sm = pd.DataFrame(seed_metrics)

    rand_q_mean = float(sm.loc[sm["method"] == "random", "queries_to_top5pct"].mean())
    for method in curves_df["method"].unique():
        sub = sm[sm["method"] == method]
        q_mean = float(sub["queries_to_top5pct"].mean())
        rows.append(
            {
                "method": method,
                "n_seeds": int(len(sub)),
                "best_feasible_mean_MPa": float(sub["final_best_feasible_MPa"].mean()),
                "best_feasible_std_MPa": float(sub["final_best_feasible_MPa"].std(ddof=1)),
                "infeasible_mean": float(sub["infeasible_queries"].mean()),
                "infeasible_std": float(sub["infeasible_queries"].std(ddof=1)),
                "top5pct_hit_rate": float(sub["hit_top5pct"].mean()),
                "queries_to_top5pct_mean": q_mean,
                "queries_to_top5pct_std": float(sub["queries_to_top5pct"].std(ddof=1)),
                "af_vs_random": rand_q_mean / q_mean if q_mean > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_benchmark_for_threshold(
    df_pool: pd.DataFrame,
    cfg: dict,
    threshold: float,
    methods: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all methods across all configured seeds for one elongation threshold."""
    ds = cfg["dataset"]
    bo = cfg["bo"]
    seeds = [int(s) for s in cfg["seeds"]]

    X = df_pool[ds["feature_cols"]].to_numpy(dtype=float)
    y_target = df_pool[ds["target_col"]].to_numpy(dtype=float)
    y_constr = df_pool[ds["constraint_col"]].to_numpy(dtype=float)
    formulas = df_pool[ds["id_col"]].astype(str).tolist()

    budget = int(bo["budget"])
    n_init = int(bo["n_init"])
    assert budget <= int(0.10 * len(df_pool)), (
        f"Budget {budget} exceeds 10% of pool ({len(df_pool)})."
    )

    records = []
    for method in methods:
        for seed in seeds:
            oracle = HiddenLabelOracle(
                X=X,
                y_target=y_target,
                y_constraint=y_constr,
                formulas=formulas,
                constraint_threshold=threshold,
                budget=budget,
            )
            hist = run_campaign(
                oracle=oracle,
                method=method,
                n_init=n_init,
                seed=seed,
                init_strategy=bo["init_strategy"],
                ucb_beta=float(bo["ucb_beta"]),
                n_restarts=int(bo.get("gp_n_restarts", 3)),
            )
            assert len(hist) == budget, f"Expected {budget} steps, got {len(hist)}"
            for r in hist:
                records.append(
                    {
                        "threshold": threshold,
                        "method": method,
                        "seed": seed,
                        "step": r.step,
                        "idx": r.idx,
                        "formula": r.formula,
                        "yield_strength": r.target,
                        "elongation": r.constraint,
                        "feasible": r.feasible,
                        "best_feasible_so_far": r.best_feasible_so_far,
                    }
                )

    curves_df = pd.DataFrame(records)
    feas_targets = y_target[y_constr >= threshold]
    top_q = float(bo.get("top_feasible_quantile", 0.95))
    top_target = float(np.quantile(feas_targets, top_q))

    summary_df = summarize_runs(curves_df, top_target=top_target, budget=budget)
    summary_df.insert(0, "threshold", threshold)
    summary_df["top5pct_target_MPa"] = top_target
    summary_df["pool_best_feasible_MPa"] = float(np.max(feas_targets))
    return curves_df, summary_df


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    df_pool = load_processed_pool(cfg)
    ds = cfg["dataset"]
    bo = cfg["bo"]
    out = cfg["outputs"]

    results_dir = ROOT / out["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    primary_thr = float(ds["constraint_threshold"])
    methods = list(bo["methods"])

    print(
        f"Loaded pool: {len(df_pool)} steels | budget={bo['budget']} "
        f"(n_init={bo['n_init']}) | seeds={len(cfg['seeds'])} | primary elongation >= {primary_thr:.1f}%"
    )

    curves_df, summary_df = run_benchmark_for_threshold(
        df_pool=df_pool,
        cfg=cfg,
        threshold=primary_thr,
        methods=methods,
    )

    curves_path = ROOT / out["curves_csv"]
    summary_path = ROOT / out["summary_csv"]
    curves_df.to_csv(curves_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved {len(curves_df):,} trajectory rows -> {curves_path}")
    print(f"Primary summary (elongation >= {primary_thr:.1f}%):")
    print(
        summary_df[
            [
                "method",
                "best_feasible_mean_MPa",
                "best_feasible_std_MPa",
                "infeasible_mean",
                "infeasible_std",
                "top5pct_hit_rate",
                "af_vs_random",
            ]
        ].to_string(index=False)
    )

    # Sensitivity across 5%, 10%, 15% for key comparison methods
    sens_thresholds = [float(t) for t in ds.get("sensitivity_thresholds", [5.0, 10.0, 15.0])]
    sens_methods = ["random", "ei", "cei"]
    sens_summaries = []
    for thr in sens_thresholds:
        if abs(thr - primary_thr) < 1e-9:
            sens_summaries.append(summary_df[summary_df["method"].isin(sens_methods)].copy())
        else:
            _, s_df = run_benchmark_for_threshold(
                df_pool=df_pool,
                cfg=cfg,
                threshold=thr,
                methods=sens_methods,
            )
            sens_summaries.append(s_df)

    sens_df = pd.concat(sens_summaries, ignore_index=True)
    sens_path = ROOT / out["threshold_summary_csv"]
    sens_df.to_csv(sens_path, index=False)

    print(f"\nSaved threshold sensitivity ({len(sens_df)} rows) -> {sens_path}")
    print(
        sens_df[
            [
                "threshold",
                "method",
                "best_feasible_mean_MPa",
                "best_feasible_std_MPa",
                "infeasible_mean",
                "pool_best_feasible_MPa",
            ]
        ].to_string(index=False)
    )
    print(f"\nCompleted in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

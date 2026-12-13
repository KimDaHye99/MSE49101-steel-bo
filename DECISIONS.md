# Design Decisions Log (Checklist A1–A10)

Every modeling choice, alternative considered, and quantitative justification is logged below for the 10-minute presentation defense.

---

## 1. Problem, Oracle & Pool Preprocessing (A1–A2)
- **Application & Query Cost**: Structural steel alloy design (Slide 29) — maximizing experimental **yield strength (MPa)** subject to a **ductility constraint** (`elongation >= 5%`). Each query represents melting, thermomechanical processing, and tensile testing a new alloy composition.
- **Testable Question (A1)**: Within a 30-query budget (10% of the 303-steel pool), can constrained BO (GP + cEI / cUCB) beat random search in mean best feasible yield strength (`elongation >= 5%`) by at least 100 MPa while cutting infeasible queries compared to unconstrained EI?
- **Oracle & Source (A2)**: Frozen experimental database `steel_strength` (Citrine Informatics, loaded reproducibly via `matminer.datasets.load_dataset("steel_strength")`, 312 raw steels).
- **Preprocessing & Pool Size (A2)**: Dropped the 9 steels with missing `elongation` labels (0 duplicate formulas, 0 missing features/targets remaining) → **final pool = 303 unique steels** (289 feasible ≥ 5%, 14 infeasible < 5%; pool feasible optimum = **2,510.3 MPa** at 7.7% elongation, composition `Ni 17.5, Co 11.5, Mo 4.2 wt%`).
- **Budget & Hidden Labels (A2)**: **30 queries** (10% course cap for pool < 1,500; includes 5 starting points + 25 adaptive steps). Labels are hidden inside `HiddenLabelOracle` (`src/oracle.py`) and verified by an automated no-peeking test (`tests/test_no_peeking.py`) that scrambles all unqueried labels and proves identical trajectories.

## 2. Representation & Feature Scaling (A3)
- **Choice**: **13 elemental weight-percent features** (`c, mn, si, cr, ni, mo, v, n, nb, co, w, al, ti`), standardized **in-loop** (`StandardScaler` fit strictly on queried observations `X_obs`).
- **Alternatives Considered**: 132-dimensional Magpie composition descriptors.
- **Why**: With only 5–30 queried points per campaign, a 132D feature space severely over-parameterizes a GP kernel; the 13 measured alloying wt% columns directly capture steel chemistry without high-dimensional overfitting, and in-loop scaling prevents pool-wide data leakage.

## 3. Surrogate Model, Uncertainty & Hyperparameter Fit (A3)
- **Choice**: Two independent **Gaussian Processes** (`scikit-learn` `GaussianProcessRegressor`, `normalize_y=True`) with isotropic `ConstantKernel * Matern(nu=2.5) + WhiteKernel` — one for yield strength and one for elongation (updated on both feasible and infeasible queries).
- **Uncertainty Estimate**: Posterior predictive standard deviation σ(x) from each GP.
- **Hyperparameter Fitting**: Marginal log-likelihood maximization via multi-start L-BFGS-B (`n_restarts_optimizer=3`).
- **Diagnostic Check (5-fold CV on 303 steels)**: Yield-strength GP achieves `R² = 0.72`, `RMSE = 161 MPa`, and `79%` ±1σ coverage (slightly conservative uncertainty). Note that prediction error is naturally larger during early small-sample sequential BO steps (5–30 queries).
- **Alternatives Considered**: ARD Matérn-5/2 (13 separate lengthscales), Random Forest ensemble.
- **Why**: Isotropic Matérn-5/2 avoids fitting 13 lengthscales on as few as 5 points, includes explicit observation noise (`WhiteKernel`) for noisy experimental tensile tests, and provides closed-form Gaussian posteriors needed for exact `P(feasible)`.

## 4. Acquisition Rule & Exploration Balance (A4)
- **Choices Compared**:
  - `random`: Uniform random search baseline (required by A6).
  - `greedy_mean`: Exploitation-only (`shifted μ_y × P(feasible)`).
  - `ei`: Unconstrained Expected Improvement (`EI(x)`, ignores ductility constraint).
  - `cei`: Constrained EI (`EI(x) × P(elongation >= 5%)`, Slide 23).
  - `cucb`: Constrained UCB (`UCB(β=2.0) × P(elongation >= 5%)`).
- **Exploration Balance**: `EI` automatically weights predictive uncertainty σ(x) against mean improvement above the best feasible observation; `cUCB` explicitly controls exploration via `β = 2.0`; multiplying by `P(feasible) = Φ((μ_c - τ) / σ_c)` steers queries away from below-5%-elongation steels. Infeasible queries consume budget but still update both GPs (Slide 23).
- **Step-Level Example (seed 10, query 12)**: Unconstrained `EI` picks a candidate at `P(feasible) = 0.59` (true `2.0%` elongation, infeasible), whereas `cEI` selects a candidate at `P(feasible) = 0.88` (true `13.0%` elongation, feasible), avoiding the infeasible query even though it does not surpass the incumbent `1,798.3 MPa` on that single step.

## 5. Starting Points (A5)
- **Method & Count**: **5 starting points** (17% of the 30-query budget), drawn by **uniform random sampling without replacement** per seed, **shared identically** across all methods on each seed.
- **Alternatives Considered**: 10 starting points (burns 1/3 of the 30-query budget); nearest-to-LHS/Sobol space-filling (requires discrete nearest-neighbor mapping and differs from random baseline starts).
- **Why**: Five points balance providing a minimal initial sample to fit a GP kernel in a 13-dimensional feature space against preserving **25 adaptive BO queries (83% of the budget)**, while sharing identical starts across methods isolates pure adaptive gains over random search.

## 6. Evaluation Metric & Random Baseline (A6–A7)
- **Metrics (20 seeds, `0..19`)**:
  1. Best feasible yield strength at budget = 30 (mean ± std, MPa)
  2. Infeasible query count out of 30 (mean ± std)
  3. Top-5% feasible hit rate (≥ 1,949.0 MPa) and right-censored Acceleration Factor (`AF = n_random / n_method`, with non-hitting seeds censored at `budget = 30`)
- **Key Results (`elongation >= 5%`, pool optimum = 2,510.3 MPa)**:
  - `random`: 2,152.9 ± 277.1 MPa | 1.25 ± 0.91 infeasible | 65% hit rate | AF = 1.00
  - `greedy_mean`: 2,069.2 ± 262.1 MPa | 2.35 ± 1.60 infeasible | 65% hit rate | AF = 0.97
  - `ei` (unconstrained): 2,325.6 ± 242.5 MPa | 5.00 ± 1.86 infeasible | 95% hit rate | AF = 1.43
  - **`cei` (constrained)**: **2,328.2 ± 237.0 MPa** (+175.3 MPa vs. random, paired 95% CI `[+35.4, +316.0]`; +2.6 MPa vs. EI) | **3.85 ± 1.87 infeasible** (-23% vs. EI, paired 95% CI `[-1.80, -0.55]`) | **95% hit rate** | **AF = 1.26**
  - **`cucb` (β=2)**: **2,369.0 ± 233.9 MPa** (+216.1 MPa vs. random, paired 95% CI `[+78.1, +353.9]`) | **3.45 ± 1.47 infeasible** (-31% vs. EI, paired 95% CI `[-2.35, -0.75]`) | **95% hit rate** | **AF = 1.17**

## 7. Failure / Stall Analysis & Design Limitation (A8–A10)
- **Where the Loop Stalled / Failed (A8)**:
  - In `fig4_stall_analysis`, `cEI` (seed 18) stalled flat at `1,870.6 MPa` from queries 17–30: even though its initial 5 points already included two high-Co alloys (`Co = 15.1%`, `13.0%`) and 11 of its final 13 queries met `elongation >= 5%`, none exceeded `1,870.6 MPa`, reflecting the combined effect of missing the simultaneous high-Ni, high-Co region in initialization and small-sample GP error. Meanwhile, unconstrained `EI` (seed 10) incurred **9/30 infeasible queries** (`elongation < 5%`) and plateaued at `2,006.0 MPa`.
  - Pure exploitation (`greedy_mean`, 2,069.2 MPa) underperformed random search (2,152.9 MPa), confirming uncertainty-driven exploration is essential.
  - In `fig5_threshold_sensitivity`, tightening the constraint from 5% to 10% and 15% (49.8% feasible) causes both `EI` (1,432.5 MPa, 24.6 infeasible) and `cEI` (1,502.9 MPa, 18.9 infeasible) to **drop below random search** (1,629.4 MPa, 16.2 infeasible), because the small-sample constraint GP underestimates infeasibility near high-strength clusters where strength and ductility strongly anti-correlate.
- **Design Limitation (A9)**: The dataset provides **composition only** without heat-treatment or processing history (which strongly governs steel yield strength and ductility), creating irreducible label noise (`RMSE = 161 MPa`, wide seed spread `±234–277 MPa`) and narrowing our claim strictly to composition-only screening on this 303-steel Citrine pool.
- **Scoped Conclusion (A10)**: At the 5% ductility threshold, 20-seed mean improvement (`+175 MPa` for `cEI`, `+216 MPa` for `cUCB`, paired 95% CIs strictly > 0) exceeded our +100 MPa target, though wide seed spread (`±234–277 MPa`, CI lower bounds `+35` and `+78 MPa`) means a +100 MPa gain is not guaranteed on every run. Scoped one-sentence answer: within 30 queries on this 303-steel composition-only pool at 5% elongation, constrained BO beats random search by 175–216 MPa on average, lifts top-5% hit reliability from 65% to 95%, and significantly cuts EI's infeasible queries by 23–31%, though its advantage breaks down if ductility requirements tighten to 15%.

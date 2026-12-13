# Structural Steels — Constrained Bayesian Optimization (MSE49101)

Retrospective pool-based Bayesian Optimization on the experimental `steel_strength` dataset (Citrine Informatics via `matminer`), optimizing **yield strength (MPa)** subject to **elongation ≥ 5%** within a 30-query budget (10% of the 303 cleaned steels, across 20 seeds).

## Repository Contents

```text
MSE49101-steel-bo/
├── README.md                 # Reproducible run instructions (Checklist B1)
├── AGENTS.md                 # Project rules (budget, random baseline, no-peeking)
├── DECISIONS.md              # Modeling choices, alternatives, and rationale (A3–A5)
├── config.yaml               # Pool, budget (30), n_init (5), methods, and 20 seeds (B2)
├── environment.yml           # Conda environment `mi` (Python 3.11)
├── src/
│   ├── data.py               # matminer loader & cleaning (312 -> 303 steels)
│   ├── oracle.py             # HiddenLabelOracle (one-at-a-time label reveal)
│   └── bo.py                 # In-loop scaler, 2-GP Matérn-5/2 surrogates, acquisitions
├── scripts/
│   ├── 01_prepare_data.py    # Clean steel_strength pool & plot dataset trade-off
│   ├── 02_run_bo.py          # Run 20-seed benchmark (5 methods + 5/10/15% sensitivity)
│   └── 03_plot_results.py    # Generate all figures into figures/
└── tests/
    ├── test_setup.py         # Config invariants & .gitignore checks
    └── test_no_peeking.py    # Automated hidden-label & pool-integrity proof
```

## Quickstart (Checklist B1 & B2)

1. **Create and activate the `mi` conda environment**:
   ```bash
   conda env create -f environment.yml
   conda activate mi
   ```

2. **Run the full pipeline (zero edits)**:
   ```bash
   python scripts/01_prepare_data.py
   python scripts/02_run_bo.py
   python scripts/03_plot_results.py
   ```

3. **Run automated tests**:
   ```bash
   pytest -v
   ```

## Headline Results (`elongation >= 5%`, 30 queries, 20 seeds)

| Method | Best Feasible YS (MPa) | Infeasible Queries (/30) | Top-5% Hit Rate | AF vs. Random |
|---|---:|---:|---:|---:|
| Random | 2152.9 ± 277.1 | 1.25 ± 0.91 | 65% | 1.00 |
| Greedy Mean | 2069.2 ± 262.1 | 2.35 ± 1.60 | 65% | 0.97 |
| EI (Unconstrained) | 2325.6 ± 242.5 | 5.00 ± 1.86 | 95% | 1.43 |
| cEI (Constrained) | 2328.2 ± 237.0 | 3.85 ± 1.87 | 95% | 1.26 |
| **cUCB (β=2)** | **2369.0 ± 233.9** | **3.45 ± 1.47** | **95%** | **1.17** |

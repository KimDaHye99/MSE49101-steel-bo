# Structural Steels — Constrained Bayesian Optimization (MSE49101)

Retrospective pool-based Bayesian Optimization campaign on the experimental `steel_strength` dataset (Citrine Informatics via `matminer`), optimizing **yield strength (MPa)** subject to an **elongation ductility constraint** within a strict 10% query budget (**30 queries** on **303 cleaned steels**, across **20 seeds**).

## Project Structure

```text
01_AI_material_BO/
├── AGENTS.md                 # Agent instructions (Antigravity / Claude Code / Codex)
├── README.md                 # Reproducible run instructions (Checklist B1)
├── DECISIONS.md              # Modeling choices, rationale, and results log (A1–A10)
├── config.yaml               # Pool, budget (30), n_init (5), methods, and 20 seeds (B2)
├── environment.yml           # Reproducible conda env `mi` (Python 3.11)
├── .gitignore                # Ignores .env, data/raw/, caches, and large audio files
├── docs/CHECKLIST.md         # Grading rubric tracker (A1–A10, B1–B2)
├── src/
│   ├── data.py               # Reproducible matminer loader & cleaning (312 -> 303 steels)
│   ├── oracle.py             # HiddenLabelOracle enforcing one-at-a-time query reveals
│   └── bo.py                 # In-loop StandardScaler, 2-GP Matérn-5/2 surrogates, acquisitions
├── scripts/
│   ├── 00_load.py            # W09-1 Step 8 smoke test (matbench_expt_gap)
│   ├── 01_prepare_data.py    # Clean steel_strength pool & plot fig1_dataset_tradeoff
│   ├── 02_run_bo.py          # Run 20-seed benchmark (5 methods + 5%/10%/15% sensitivity)
│   ├── 03_plot_results.py    # Generate publication-quality figures (fig0–fig5, .png + .svg)
│   └── 04_make_slides.py     # Assemble figure-only slides (.pptx + submission .pdf)
├── tests/
│   ├── test_setup.py         # Config invariants & .gitignore checks
│   └── test_no_peeking.py    # Automated hidden-label & pool-integrity proof
├── results/                  # curves.csv, summary.csv, threshold_summary.csv
├── figures/                  # fig1–fig5 (.png + .svg) following plot-standards.md
└── slides/                   # Final figure-only PDF slides
```

## Quickstart — Reproducible From a Fresh Clone (Checklist B1 & B2)

1. **Create and activate the `mi` conda environment**:
   ```bash
   conda env create -f environment.yml
   conda activate mi
   ```
   *(In VS Code: `Cmd+Shift+P` → `Python: Select Interpreter` → choose `mi`.)*

2. **Run the full pipeline (zero edits required)**:
   ```bash
   python scripts/01_prepare_data.py
   python scripts/02_run_bo.py
   python scripts/03_plot_results.py
   python scripts/04_make_slides.py
   ```

3. **Run automated no-peeking and setup tests**:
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

## Attribution

Plotting rules and reference skills under `.agents/` are sourced from [ScientificAILab/AtomisticSkills](https://github.com/ScientificAILab/AtomisticSkills) (MIT License).

# Project: Can constrained Bayesian optimization beat random search on a 303-steel experimental pool (elongation >= 5%) within a 30-query budget?

## Core Rules (MSE49101 Materials Informatics)
- Python: use conda env `mi` only; never install packages outside it. Ask before installing or upgrading any package.
- Data: keep raw datasets in `data/raw/` (gitignored) and cleaned/featurized tables in `data/processed/`; store API keys only in `.env` (never print or commit them).
- Hidden labels (no-peeking): labels stay hidden behind `src/oracle.py` (`HiddenLabelOracle`) and are revealed one at a time only through `oracle.query(idx)`. Maintain the automated no-peeking test in `tests/test_no_peeking.py`.
- Budget & reproducibility: keep pool settings, query budget (`30` queries = 10% of the 303-steel pool, including `5` starting points), random baseline (same pool, budget, starting points, seeds), and 20 seeds (`0..19`) in `config.yaml`. Report mean ± std across seeds.
- Sanity checks: every script prints row counts and at least one sanity check.
- No synthetic fallback: never generate synthetic data as a fallback when a dataset or API fails to load.
- Safety: ask before deleting files; never run destructive commands (`rm -rf`, `git push --force`).

## Workflow & Documentation
- Plan before writing code; keep steps small, verify each step, and commit verified milestones.
- Log modeling choices (representation, surrogate, hyperparameters, acquisition rule, starting points, constraints, limitations) and alternatives in `DECISIONS.md`.
- Track final talk and reproducibility criteria (Checklist A1–A10, B1–B2) in `docs/CHECKLIST.md`.
- Keep `README.md` executable from a fresh clone with zero edits.

## Imported References (from ScientificAILab/AtomisticSkills)
- Plotting rules: follow `.agents/rules/plot-standards.md` (font size 14, `figsize=(6, 5)` or `(5, 5)`, `linewidth=2.5`, `ax.grid(False)`, `ax.legend(frameon=False)`, bold axis labels, save both `.png` and `.svg`). Note: final slides must contain one finding title and figures only (no bullets, paragraphs, or text boxes).
- Skills in `.agents/skills/`:
  - `ml-bayesian-optimization`: reference GP + EI / Sobol / BO plotting scripts. **Important distinction**: AtomisticSkills' script optimizes continuous ranges, whereas this course project runs **pool-based retrospective BO** over a frozen dataset with hidden labels, a random baseline, and multiple seeds.
  - `general-presentation`: `python-pptx` helper (`slide_utils.py`) for assembling figure-only slides.
  - `general-fair-data-review`: pre-submission FAIR & reproducibility audit checklist.

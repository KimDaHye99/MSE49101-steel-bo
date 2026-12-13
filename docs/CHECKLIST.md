# MSE49101 Final Project Checklist

- **Deadline**: Sunday, December 13, 23:59
- **Deliverables**:
  1. Slides as **PDF** (`slides/`) — **one sentence title (~15 words or fewer) + figures only** (NO bullet points, paragraphs, text boxes, text screenshots, or speaker notes)
  2. **Audio recording** of the full 10-minute talk in English
  3. **Code** at a fixed Git commit or tag, with `environment.yml` and `config.yaml` seeds
- **Grading**: 12 checklist items × 5 points = 60 points (40% of course grade). Every part of an item is required (no partial credit). Recording sets the ceiling for Checklist A.

---

## Checklist A · The Talk (10 items × 5 pts)

- [ ] **A1**: State the problem and query cost; before results, state a testable question with a number.
- [ ] **A2**: Name oracle and source, pool size after preprocessing, budget, and hidden labels.
- [ ] **A3**: Justify representation and surrogate; name the uncertainty estimate and hyperparameter fit.
- [ ] **A4**: Justify the acquisition rule by the goal; explain how exploration is balanced.
- [ ] **A5**: Say how the starting points were chosen, how many, and why.
- [ ] **A6**: Before results, state the metric, seeds, and random baseline (same pool, budget, seeds).
- [ ] **A7**: Read a figure (axes, spread); compare metric vs. random; slide title states the finding.
- [ ] **A8**: Show in a figure where the loop stalled or failed; explain why with evidence.
- [ ] **A9**: State one design limitation and how it narrows your claim.
- [ ] **A10**: Say if the expectation held; end with a scoped one-sentence answer.

---

## Checklist B · Reproducibility (2 items × 5 pts)

- [ ] **B1**: The code runs from `README.md` with the stated environment (`environment.yml`), with no edits.
- [ ] **B2**: The rerun reproduces the headline number within the reported spread (mean ± std over seeds).

### Weekly Reproducibility Drill
1. Freshly clone the repository into a temporary folder.
2. Recreate/activate `conda env mi` from `environment.yml`.
3. Follow `README.md` step-by-step without editing any code.
4. Confirm `pytest` passes and the headline metric reproduces within reported spread.

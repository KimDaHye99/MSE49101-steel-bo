# MSE49101 Final Project Checklist

- **Deadline**: Sunday, December 13, 23:59
- **Deliverables**:
  1. Slides as **PDF** (`slides/MSE49101_Steel_BO.pdf`) — **one sentence title (≤ 15 words) + figures only** (NO bullet points, paragraphs, text boxes, text screenshots, or speaker notes)
  2. **Audio recording** of the full ~9-minute talk in English (using `docs/TALK_SCRIPT.md` / PPTX speaker notes)
  3. **Code** at fixed Git tag `v1.0-submission`, with `environment.yml` and `config.yaml` seeds
- **Grading**: 12 checklist items × 5 points = 60 points (40% of course grade). Every part of an item is required (no partial credit). Recording sets the ceiling for Checklist A.

---

## Checklist A · The Talk (10 items × 5 pts)

- [x] **A1**: State the problem and query cost; before results, state a testable question with a number. *(Slide 2, `docs/TALK_SCRIPT.md`)*
- [x] **A2**: Name oracle and source, pool size after preprocessing, budget, and hidden labels. *(Slides 2 & 6, `src/oracle.py`, `tests/test_no_peeking.py`)*
- [x] **A3**: Justify representation and surrogate; name the uncertainty estimate and hyperparameter fit. *(Slide 4, `DECISIONS.md`)*
- [x] **A4**: Justify the acquisition rule by the goal; explain how exploration is balanced. *(Slide 5, `DECISIONS.md`)*
- [x] **A5**: Say how the starting points were chosen, how many, and why. *(Slide 3, `DECISIONS.md`)*
- [x] **A6**: Before results, state the metric, seeds, and random baseline (same pool, budget, seeds). *(Slide 6, strictly before Slide 7 results)*
- [x] **A7**: Read a figure (axes, spread); compare metric vs. random; slide title states the finding. *(Slides 7 & 8)*
- [x] **A8**: Show in a figure where the loop stalled or failed; explain why with evidence. *(Slide 9, `fig4` & `fig5`)*
- [x] **A9**: State one design limitation and how it narrows your claim. *(Slide 9, composition-only without heat treatment)*
- [x] **A10**: Say if the expectation held; end with a scoped one-sentence answer. *(Slide 9, honest mean vs. spread verdict + 1-sentence conclusion)*

---

## Checklist B · Reproducibility (2 items × 5 pts)

- [x] **B1**: The code runs from `README.md` with the stated environment (`environment.yml`), with no edits. *(Verified via fresh clone in `/tmp/mi_fresh_check`)*
- [x] **B2**: The rerun reproduces the headline number within the reported spread (mean ± std over seeds). *(Verified exact deterministic match on fresh clone)*

# MSE49101 Final Presentation Script (English Recording Guide)

- **Speaker**: Dahye Kim (`dahye1557@unist.ac.kr`, Department of Materials Science and Engineering, UNIST)
- **Slides**: `slides/MSE49101_Steel_BO.pdf` (9 slides, figure-only, zero speaker notes) / `slides/MSE49101_Steel_BO.pptx` (identical UNIST / MSML Lab design + synchronized speaker notes)
- **Length**: **1,164 words** (**~8 min 57 sec @ 130 wpm**, ~9 min 19 sec @ 125 wpm — safely under the 10-minute cut-off)

---

## Slide-by-Slide Script

### Slide 1 — Cover (37 words, ~17 sec)
> Hello, I am Dahye Kim from Materials Science and Engineering at UNIST. Today I present a retrospective constrained Bayesian optimization study on experimental structural steels, testing whether Gaussian-process search finds strong, ductile alloys within a 30-query budget.

---

### Slide 2 — Problem, Oracle & Pool (139 words, ~64 sec)
*Title: `High yield strength trades off against ductility near 5% across 303 experimental steels.`*
> Designing structural steels requires pushing yield strength upward without losing ductility. Each experiment is costly — requiring alloy melting, thermomechanical processing, and tensile testing. Before seeing any results, we ask a testable question: within 30 queries — 10 percent of our pool — can constrained BO beat random search in mean best feasible yield strength at elongation at least 5 percent by at least 100 megapascals, while reducing infeasible queries compared to unconstrained EI?
>
> Our frozen oracle is Citrine Informatics' `steel_strength` dataset via `matminer`. Dropping 9 alloys missing elongation from 312 raw steels leaves 303 unique candidates: 289 feasible, 14 infeasible below 5 percent, and a feasible optimum at 2,510 megapascals and 7.7 percent elongation — containing 17.5 weight percent Ni, 11.5 percent Co, and 4.2 percent Mo. All labels remain hidden until queried one alloy at a time.

---

### Slide 3 — Starting Points (102 words, ~47 sec)
*Title: `Five shared random starts balance initial GP fitting with 25 adaptive queries.`*
> With fewer than 1,500 candidates, the 10 percent budget caps each campaign at 30 total queries, starts included. We initialize each seed with 5 starting steels chosen by uniform random sampling without replacement — shown as blue stars for seed 2 among 298 hidden gray candidates.
>
> Five starts strike a practical balance: they provide a minimal sample to fit an initial GP kernel in our 13-dimensional composition space while preserving 25 adaptive queries — 83 percent of the budget — for guided search. Every method shares the exact same 5 starts on each seed for a fair, matched comparison against random search.

---

### Slide 4 — Representation & Surrogate (125 words, ~58 sec)
*Title: `Matérn-5/2 GPs on 13 alloy elements reach 5-fold CV R²=0.72 with conservative σ.`*
> We represent each steel using its 13 measured alloying element weight percents rather than 132 Magpie descriptors, which overfit on 5 to 30 observations. A `StandardScaler` is fitted strictly in-loop on queried steels to prevent leakage.
>
> We train two independent Gaussian processes — for yield strength and elongation — updated on both feasible and infeasible queries. Each uses an isotropic Constant times Matérn-5/2 kernel plus a `WhiteKernel` for experimental noise. Uncertainty comes from the posterior predictive standard deviation sigma, and hyperparameters are fitted via marginal log-likelihood maximization with multi-start L-BFGS-B. On 5-fold cross-validation across all 303 steels, the strength GP reaches R-squared 0.72, RMSE 161 megapascals, and 79 percent one-sigma coverage — conservative error bars, though prediction error is larger during early small-sample sequential search.

---

### Slide 5 — Acquisition Rule (138 words, ~64 sec)
*Title: `Constrained acquisition multiplies EI by feasibility probability to avoid infeasible steels.`*
> To maximize yield strength while enforcing elongation at least 5 percent, our acquisition rule uses constrained Expected Improvement, cEI — multiplying EI above the best feasible steel by the constraint GP's feasibility probability, P of elongation at least 5 percent. We also benchmark constrained UCB with beta equal to 2, unconstrained EI, and exploitation-only Greedy Mean.
>
> Predictive uncertainty sigma in EI and beta equals 2 in cUCB balance exploration against exploitation, while P of feasibility steers queries away from below-5-percent-elongation regions. In this real snapshot at query 12 of seed 10, unconstrained EI selects the orange diamond at 0.59 feasibility probability — truly infeasible at 2 percent elongation — whereas cEI chooses the blue star at 0.88 probability, feasible at 13 percent, avoiding the violation even though it does not beat the incumbent 1,798 megapascals on that step.

---

### Slide 6 — Closed Loop & Evaluation Protocol (121 words, ~56 sec)
*Title: `Each query reveals one hidden label, updates both GPs, and repeats 30 times.`*
> This diagram summarizes the closed loop. From 5 shared starts, each step fits the in-loop scaler and both GPs on queried steels only, scores the remaining pool, and queries one alloy from `HiddenLabelOracle`. Each query reveals both properties; infeasible queries still consume budget and update both GPs to refine the boundary through 30 queries. An automated `pytest` no-peeking test scrambles unqueried labels and proves identical trajectories.
>
> Before showing results, our benchmark runs across 20 fixed seeds, 0 to 19, against uniform random search on the identical 303-steel pool, 30-query budget, 5 shared starts, and 20 seeds. We report mean plus or minus one standard deviation for best feasible yield strength, infeasible count, top-5-percent hit rate above 1,949 megapascals, and Acceleration Factor.

---

### Slide 7 — Results: Convergence (131 words, ~60 sec)
*Title: `Constrained BO beats random search by 175–216 MPa within 30 queries.`*
> On our main convergence plot, the horizontal axis tracks queries 1 to 30 with the dotted line at 5 starts, and the vertical axis tracks best feasible yield strength in megapascals, with the 2,510-megapascal optimum at top. Curves show the 20-seed mean and shaded bands show plus or minus one standard deviation for Random and cEI.
>
> By query 30, random search reaches 2,153 plus or minus 277 megapascals, while Greedy Mean drops to 2,069 megapascals by stalling locally without exploration. Uncertainty-aware BO pulls ahead: EI reaches 2,326, cEI reaches 2,328 plus or minus 237 megapascals — plus 175 over random, paired 95 percent CI plus 35 to plus 316 — and cUCB leads at 2,369 plus or minus 234 megapascals, beating random by 216 with CI plus 78 to plus 354.

---

### Slide 8 — Results: Infeasible Queries & Hit Reliability (132 words, ~61 sec)
*Title: `Constrained BO cuts EI's infeasible queries by 23–31% while reaching 95% hit rate.`*
> Panel (a) compares infeasible below-5-percent-elongation queries out of 30 with plus or minus one standard deviation error bars. Random averages 1.25 infeasible queries, matching the 4.6 percent base rate, whereas unconstrained EI incurs 5.00 plus or minus 1.86. Crucially, cEI preserves essentially identical strength to EI — plus 2.6 megapascals — while significantly cutting infeasible queries by 23 percent to 3.85, paired 95 percent CI minus 1.80 to minus 0.55; cUCB cuts them by 31 percent to 3.45. Again, infeasible queries still inform both GPs.
>
> Panel (b) shows top-5-percent feasible hit rate above 1,949 megapascals with Acceleration Factor right-censored at budget 30 for non-hitting seeds. Random and Greedy Mean succeed in only 65 percent of seeds, whereas EI, cEI, and cUCB all reach 95 percent with AF of 1.43, 1.26, and 1.17.

---

### Slide 9 — Stall/Failure Analysis, Limitation & Scoped Takeaway (239 words, ~110 sec)
*Title: `BO stalls on poor starts and drops below random at 15% elongation.`*
> Finally, where did our loop stall or fail? In panel (a), median cEI on seed 2 reaches 2,487 megapascals, whereas worst-case cEI on seed 18 stalls at 1,871 from query 17 to 30: although 11 of its final 13 queries were feasible, none surpassed 1,871 because its initial 5 points missed the simultaneous high-Ni, high-Co region and small-sample GP error stalled exploration. Unconstrained EI on seed 10 incurs 9 infeasible queries and plateaus at 2,006.
>
> In panel (b), tightening elongation to 15 percent makes half the pool infeasible under strong strength-ductility anti-correlation; small-sample constraint GP error causes EI at 1,432 and cEI at 1,503 megapascals to drop below random at 1,629.
>
> Our key limitation is composition-only data without heat-treatment or processing history, creating irreducible noise and narrowing our claim strictly to composition-only screening on this 303-steel Citrine pool.
>
> Did our expectation hold? In 20-seed mean gain at 5 percent elongation, constrained BO exceeded plus 100 megapascals (plus 175 to plus 216, paired CI above zero), though wide seed spread (CI lower bounds plus 35 and plus 78) means plus 100 is not guaranteed every run. In one sentence: within 30 queries on this 303-steel composition-only pool at 5 percent elongation, constrained BO beats random by 175 to 216 megapascals on average, lifts top-5-percent reliability from 65 to 95 percent, and significantly cuts EI's infeasible queries by 23 to 31 percent, though gains break down at 15 percent. Thank you.

---

## Checklist A1–A10 1:1 Verification Matrix

| Item | Required Criteria (W09-1 Slide 37) | Exact Slide & Sentence Satisfying It |
|---|---|---|
| **A1** | Problem & query cost; before results, testable question with a number | **Slide 2, Para 1**: structural steel strength–ductility trade-off; query cost = alloy melting, thermomechanical processing, tensile testing; before results asks whether constrained BO beats random by **≥ 100 MPa** within **30 queries** (≥ 5% elongation) while reducing infeasible queries vs. EI. |
| **A2** | Oracle & source, pool size after preprocessing, budget, hidden labels | **Slide 2, Para 2 & Slide 6, Para 1**: frozen oracle `steel_strength` (Citrine Informatics via `matminer`), 312 → drop 9 missing elongation → **303 unique steels**; **30-query** budget (10% cap); labels hidden in `HiddenLabelOracle`, revealed one at a time, verified by automated `pytest` no-peeking test. |
| **A3** | Justify representation & surrogate; name uncertainty & hyperparameter fit | **Slide 4, Para 1–2**: **13 wt% alloying elements** (in-loop `StandardScaler`) vs. 132D Magpie; **two independent Matérn-5/2 + WhiteKernel GPs** (yield strength & elongation); uncertainty = **posterior predictive std σ(x)**; hyperparameter fit = **marginal log-likelihood maximization via multi-start L-BFGS-B** (honest 5-fold CV `R²=0.72`, `RMSE=161 MPa`, conservative `79%` ±1σ coverage; larger error in small-sample sequential search). |
| **A4** | Justify acquisition rule by goal; say how exploration is balanced | **Slide 5, Para 1–2**: **`cEI = EI(x) × P(elongation ≥ 5%)`** and **`cUCB(β=2) × P(≥5%)`** match max-strength + ≥5% ductility goal; exploration balanced via predictive σ in EI and `β=2` in cUCB while `P(feasible)` steers away from below-5% regions (illustrated honestly on seed 10, query 12 snapshot). |
| **A5** | How starting points were chosen, how many, and why | **Slide 3, Para 1–2**: **5 starting points** per seed by **uniform random sampling without replacement**, **shared across all methods**; balances minimal initial GP kernel fit in 13D against preserving **25 adaptive queries (83% of budget)** for a matched comparison vs. random search. |
| **A6** | Before results: metric, seeds, random baseline (same pool, budget, seeds) | **Slide 6, Para 2** (strictly before Slide 7 results): **20 fixed seeds (`0..19`)**, **random baseline** on identical 303-steel pool, 30-query budget, 5 shared starts, and 20 seeds; metrics (mean ± std) = best feasible yield strength, infeasible count, top-5% hit rate (≥ 1,949 MPa), and right-censored AF. |
| **A7** | Read a figure (axes, spread); metric vs. random; title states finding | **Slides 7 & 8**: reads x/y axes, 5-start dotted line, 2,510 MPa optimum, 20-seed mean, and ±1σ shaded bands/error bars; compares all methods vs. random (`cEI` +175 MPa, `cUCB` +216 MPa; 95% vs. 65% hit rate; right-censored AF 1.17–1.43×; infeasible queries cut 23–31% vs. EI with paired 95% CI `[-1.80, -0.55]`); every title states the finding. |
| **A8** | Show in a figure where loop stalled/failed; explain why with evidence | **Slide 9, Para 1–2 (`fig4` & `fig5`)**: Panel (a) shows `cEI` seed 18 stalling at 1,871 MPa from query 17–30 (11/13 feasible, missing simultaneous high-Ni/high-Co + small-sample GP error) and unconstrained `EI` seed 10 hitting 9/30 infeasible queries; Panel (b) shows `EI` (1,432 MPa) and `cEI` (1,503 MPa) dropping below random (1,629 MPa) at ≥ 15% elongation. |
| **A9** | State one design limitation and how it narrows claim | **Slide 9, Para 3**: **composition-only data without heat-treatment or processing history** introduces irreducible noise and narrows our claim strictly to **composition-only screening on this 303-steel Citrine pool**. |
| **A10** | Say if expectation held; end with scoped one-sentence answer | **Slide 9, Para 4**: honestly notes 20-seed mean gain (+175–216 MPa, paired CI > 0) exceeded +100 MPa while wide spread (CI lower bounds +35/+78 MPa) means +100 MPa is not guaranteed every run; ends with a scoped one-sentence answer. |

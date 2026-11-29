# Kimi PPT Prompt and Presentation Script (Round 2)

Self-contained prompt and slide content for the ARIN5203 final presentation.
The deck must stay within **6 slides** and the talk within **4 minutes**. All numbers
below are the verified numbers from the frozen test run and the post-hoc SPY check;
the speaker must not invent, round differently, or reinterpret them.

---

## Part A — Global Kimi PPT Prompt Instructions

Copy this block **together with all of Part B below** into the same Kimi prompt when
generating the deck. Part B carries the required slide wording, the exact 10 bps
comparison table, the frozen statistical intervals and the speaker scripts; the deck
must reproduce that material verbatim. Do not paste Part A on its own.

**Before sending the prompt, attach the existing figure file
`final_report/figures/test_wealth.png` to the Kimi message.** Kimi cannot open a
local file path, so the path alone gives it no image to place. The attached
`test_wealth.png` is the original frozen main-result figure; Kimi must place that
exact image, unchanged, on Slide 4 and must not redraw, crop, recolour or otherwise
alter it.

> You are building a 6-slide academic presentation for the ARIN5203 final project
> *End-to-End Deep Portfolio Optimization with Risk- and Turnover-Aware Objectives*
> by Yiyang Lu, Jin Ziqi and Jingran Li.
>
> **Hard constraints**
> - Exactly 6 slides, no appendix, no backup slides.
> - Maximum presentation time 4 minutes. Follow the per-slide time budget:
>   Slide 1 = 25 s, Slide 2 = 40 s, Slide 3 = 40 s, Slide 4 = 50 s,
>   Slide 5 = 45 s, Slide 6 = 35 s. Total = 3 min 55 s.
> - The English speaker script must stay around 480–540 words in total so that it
>   fits comfortably inside 4 minutes. Do not add extra spoken text.
> - Clean, readable academic style: white background, dark text, one accent colour,
>   no animations or decorative images. Keep tables and the main result figure
>   legible at presentation size.
>
> **Data and claims**
> - You may use the verified post-hoc SPY buy-and-hold numbers supplied in this
>   document (annualized net return 14.5%, net excess Sharpe 0.68, maximum drawdown
>   26.3%, annualized volatility 17.3%). Every number on the slides must come from
>   this document or from `final_report/tables/`; never fabricate, extrapolate or
>   re-estimate a number.
> - The frozen comparison contains only the strategies tested under the frozen
>   protocol (Return only, Risk, Turnover, Risk+Turnover, LSTM, Equal weight,
>   Minimum variance, Mean variance). The post-hoc SPY buy-and-hold benchmark is
>   outside that set. Qualify every ranking claim accordingly.
> - Do not add SPY buy-and-hold to the primary test, to the secondary contrasts or
>   to the Holm correction. Keep the original 10 bps results and statistical
>   intervals exactly as reported.
> - Never claim that a difference is statistically significant. The primary
>   contrast is not significant and no secondary contrast survives Holm
>   correction; the SPY comparison is descriptive and was not tested for
>   significance.
> - Never claim that SPY buy-and-hold is superior in every dimension. Turnover has
>   lower annualized volatility (16.1% versus 17.3%) and a larger seed-level
>   dispersion; do not describe SPY as dominating all metrics.
> - Do not claim that the model has no value on any dimension beyond the reported
>   return and Sharpe comparison. The correct SPY conclusion is narrow: on this
>   test period the network did not improve annualized return or net excess Sharpe
>   over SPY buy-and-hold.
> - Treat the SPY check as a post-hoc descriptive comparison, not part of the
>   frozen protocol, and label it that way on the slide.
>
> **Output**
> - For each slide, produce: slide title, on-slide bullet text, visual or table,
>   speaker notes, and the English script.
> - Keep the required wording on Slides 4, 5 and 6 verbatim.
> - The main result figure is supplied as the attached image file
>   `test_wealth.png` (the raster copy of `final_report/figures/test_wealth.pdf`).
>   Place that attached image on Slide 4 unchanged; do not redraw or alter axes,
>   intervals or colours. If the attachment is missing, stop and ask for it rather
>   than reconstructing the figure.

---

## Part B — Slide-by-Slide Content

Include this entire part in the same Kimi prompt as Part A; it is the source material
the prompt above asks Kimi to reproduce.

### Slide 1 — Title and Research Question (25 s)

**On slide**
- Title: *End-to-End Deep Portfolio Optimization with Risk- and Turnover-Aware Objectives*
- Authors: Yiyang Lu, Jin Ziqi, Jingran Li
- ARIN5203 final project
- Research question: Does adding a variance penalty and/or a drifted-holdings L1
  turnover penalty to the training loss improve the out-of-sample performance of
  an end-to-end Transformer allocator?

**Visual:** none; a clean title slide with the research question as the single
highlighted line.

**Speaker notes:** Open by naming the question, not the result. The talk is about
whether the *training objective* shapes an end-to-end portfolio network.

**English script (~50 words):**
> This project asks a simple question. When a Transformer maps market history
> directly to portfolio weights, does the training objective matter? Specifically,
> does adding a variance penalty, a turnover penalty, or both improve out-of-sample
> performance compared with training on returns alone? We study six ETFs from 2006
> to 2025.

---

### Slide 2 — Data, Backtest and Frozen Protocol (40 s)

**On slide**
- Six ETFs: SPY, EFA, EEM, IEF, TLT, GLD.
- Splits: 2006–2017 train (625 weeks); 2018–2020 validation (156 weeks);
  2021–2025 test (260 weeks, 1,252 daily returns); cross-boundary weeks dropped.
- Backtest: next-open execution, DTB3 cash-return proxy, costs of 0, 10 and 25 bps.
- Protocol: frozen manifest, a single final-pipeline test run, and explicit
  disclosure that an earlier team implementation had already computed metrics for
  the test period, so it is not a fully untouched holdout.

**Visual:** a compact three-box timeline (train / validation / test) with weeks and
dates, plus a one-line protocol banner.

**Speaker notes:** Emphasise the one-shot test and the honest disclosure of prior
team exposure. Do not call the test period a clean holdout.

**English script (~100 words):**
> We use six ETFs covering U.S., developed and emerging equities, intermediate and
> long Treasuries, and gold. Training covers 2006 to 2017, or 625 weeks; validation
> covers 2018 to 2020, or 156 weeks; the test period covers 2021 to 2025, or 260
> weeks and 1,252 daily returns. Weeks crossing a split boundary are dropped. The
> backtester executes at the next open, accrues cash at the DTB3 rate, and runs
> costs of zero, ten and twenty-five basis points. We froze the manifest and ran
> the final pipeline once. An earlier team implementation had already seen this
> period, so it is not a fully untouched holdout.

---

### Slide 3 — Models, Objectives and Statistical Design (40 s)

**On slide**
- Small Transformer, 9,350 parameters, factorial objectives:
  `(0, 0)`, `(5, 0)`, `(0, 0.005)`, `(5, 0.005)` for (variance, turnover) penalty.
- LSTM architecture control: 6,854 parameters, joint objective.
- Baselines: Equal weight, Minimum variance, Mean-variance (`lambda = 1`).
- Seeds: 42, 43, 44 (three seeds per neural configuration).
- Inference: paired Ledoit–Wolf studentized circular-block bootstrap
  (`b = 20`, `M = 4999`), Holm correction across the 4 secondary contrasts.

**Visual:** a small 2x2 objective grid plus one line stating the bootstrap design.
No result numbers on this slide.

**Speaker notes:** The design is a factorial ablation, not a hyperparameter search.
The Holm correction covers four secondary contrasts; the primary contrast stands
alone.

**English script (~95 words):**
> The main model is a 9,350-parameter Transformer. We train it under a two-by-two
> factorial design: a variance penalty of zero or five, crossed with a turnover
> penalty of zero or 0.005. That gives four objectives: neither, variance only,
> turnover only, and both. We add a 6,854-parameter LSTM as an architecture
> control and compare against equal weight, minimum variance and mean variance.
> Each neural configuration uses three seeds: 42, 43 and 44. Inference uses a
> paired Ledoit–Wolf studentized circular-block bootstrap with block length 20 and
> 4,999 resamples, with Holm correction across the four secondary contrasts.

---

### Slide 4 — Frozen Test Results and Statistical Inference (50 s)

**On slide**
- Main result figure: place the **attached** `test_wealth.png` unchanged on this
  slide (the presenter attaches the file to the Kimi message; the path
  `final_report/figures/test_wealth.png` is only its location in the repository).
- Keep the original 10 bps results and statistical intervals unchanged:
  Risk+Turnover `-0.04`, Return only `0.26`, Equal weight `0.29`,
  Turnover `0.51`, LSTM `-0.19` (net excess Sharpe).
- Primary contrast: `Delta = -0.30`, 95% CI `[-0.87, +0.27]`, `p = 0.30`.
- No secondary contrast is significant after Holm correction
  (e.g., versus Equal weight: `Delta = -0.33`, Holm `p = 0.87`).
- Required wording, verbatim:
  `Turnover has the highest observed test Sharpe in the frozen comparison; a post-hoc SPY benchmark performs better.`
- Explicit note: SPY buy-and-hold is **not** added to the primary test or to the
  Holm correction.

**Visual:** use the attached `test_wealth.png` on the left; the five Sharpe numbers
and the primary-contrast line on the right. Keep the original statistical intervals
exactly as in the report. Do not place SPY in the figure.

**Speaker notes:** State the negative result first. The confidence interval
includes zero; "not significant" is not "equivalent". The Turnover sentence is
required wording and refers only to the frozen set.

**English script (~115 words):**
> Frozen test results at ten basis points. Risk plus turnover has a net excess
> Sharpe of minus 0.04. Return only is 0.26, equal weight 0.29, the turnover arm
> 0.51, and the LSTM minus 0.19. The primary contrast is minus 0.30, with a 95%
> confidence interval from minus 0.87 to plus 0.27 and p equal to 0.30. We find no
> evidence that the joint penalty helps. No secondary contrast is significant
> after Holm correction; for example, versus equal weight it is minus 0.33 with a
> Holm p of 0.87. Turnover has the highest observed test Sharpe in the frozen
> comparison; a post-hoc SPY benchmark performs better. SPY is not in the primary
> test or the Holm correction.

---

### Slide 5 — Turnover Arm versus Post-Hoc SPY Buy-and-Hold (45 s)

**On slide**
- Average weekly turnover fell from `0.79` to `0.13`; average SPY allocation was
  about `87%`.
- Replace the original cost-sensitivity line chart with this exact 10 bps table:

| Strategy | Annualized net return | Net excess Sharpe | Maximum drawdown |
|---|---:|---:|---:|
| Turnover, seed mean | 10.7% | 0.51 | 28.6% |
| SPY buy-and-hold | 14.5% | 0.68 | 26.3% |

- Exact slide takeaway:
  `Less trading, but no improvement in return or Sharpe over SPY buy-and-hold in this test period.`
- Exact slide annotation:
  `Post-hoc descriptive comparison; not part of the frozen protocol.`

**Visual:** the table above as the only quantitative visual on the slide. Move the
cost-sensitivity line chart's numbers into the speaker notes instead of the slide.

**Speaker notes:**
1. Volatility: Turnover annualized volatility is `16.1%` versus SPY `17.3%`. Do not
   claim that SPY dominates in all dimensions, and do not claim statistical
   significance for any SPY-versus-Turnover difference.
2. Cost-sensitivity numbers moved off the slide (test net excess Sharpe at
   0 / 10 / 25 bps):
   - Return only: `0.53 / 0.26 / -0.15`
   - Turnover: `0.55 / 0.51 / 0.44`
   - Equal weight: `0.30 / 0.29 / 0.28`
   - SPY buy-and-hold: `0.68 / 0.68 / 0.68`
3. The SPY series uses the identical backtest: same dates, opens, DTB3 accrual and
   cost model, starting from equal-weight holdings, so its only trade is the
   first execution.

**English script (exact, 64 words):**
> The turnover penalty reduced average weekly turnover from 0.79 to 0.13, but the network allocated about 87 percent to SPY. We therefore added a post-hoc buy-and-hold check using the same backtest assumptions. SPY achieved a Sharpe of 0.68, compared with 0.51 for the Turnover model. So the model reduced trading, but did not improve return or Sharpe over simply holding SPY in this period.

---

### Slide 6 — Failure Analysis, Conclusions and Future Work (35 s)

**On slide**
- Failure analysis: validation-to-test rank reversal (Spearman `-0.86`); 2022
  stock–bond drawdown with TLT exposure (`49%` for Risk+Turnover, `54%` for the
  LSTM); large seed variance. Consistent with validation-selection overfitting and
  market-regime change; this design cannot separate the two.
- Conclusions, first takeaway:
  `The planned tests did not show an improvement from the joint penalty over Return only; no contrast was significant after Holm correction.`
- Conclusions, second takeaway verbatim:
  `Turnover penalties reduced trading, but the model trailed SPY buy-and-hold in return and Sharpe.`
- Future work, verbatim:
  `Rolling validation · More training seeds · Broader asset universes`

**Visual:** three small failure points on the left, conclusions on the right, and a
single future-work line at the bottom. No new numbers.

**Speaker notes:** Keep the causal claim cautious: the design is consistent with
both overfitting and regime change, and cannot separate them. State the negative
result first: the planned tests did not show an improvement from the joint penalty
over Return only, and no contrast was significant after Holm correction. The
future-work line drops the completed SPY diagnostic and keeps only genuinely open
items.

**English script (~110 words):**
> Three points from the failure analysis. Validation and test ranks are almost
> reversed: Spearman minus 0.86. In 2022, when stocks and bonds fell together, the
> TLT exposure hurt: it was 49 percent for Risk plus Turnover and 54 percent for
> the LSTM. Seed variation was also large. These patterns are consistent with
> validation-selection overfitting and regime change, which this design cannot
> separate. First, the planned tests did not show an improvement from the joint
> penalty over Return only, and no contrast was significant after Holm correction.
> Second, turnover penalties reduced trading, but the model trailed SPY buy-and-hold
> in return and Sharpe. Future work: rolling validation, more training seeds, and
> broader asset universes.

---

## Part C — Final Checks for the Presenter

1. Attach `final_report/figures/test_wealth.png` to the Kimi message before sending
   it, and confirm Kimi placed that attached image unchanged on Slide 4 (a typed
   local path is not enough — Kimi cannot open it).
2. The deck has exactly 6 slides and the rehearsal is under 4 minutes.
3. Total English script is 480–540 words and the per-slide time budget sums to
   3 min 55 s.
4. Slide 4 reproduces the frozen figure and the original intervals unchanged; SPY
   is absent from the primary test and from the Holm correction.
5. Slide 5 contains the exact table, takeaway and annotation; the volatility note
   and the cost-sensitivity numbers live in the speaker notes.
6. Slide 6 uses the exact first and second takeaways and the exact future-work line.
7. Every number traces to this document, `final_report/tables/` or the report;
   no significance claim is made anywhere.

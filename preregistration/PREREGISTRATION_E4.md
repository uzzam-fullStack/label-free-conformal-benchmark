# Pre-registration: E4, head-to-head comparison of label-free conformal recalibration

**Project:** label-free-conformal-benchmark, *When does label-free conformal recalibration work? A cross-modality stress test under distribution shift*\
**Registered:** November 2026; the GitHub commit and the OSF Registries submission (embargoed) carry the exact date\
**Author:** Muhammad Uzzam

E4 tests whether four published label-free methods restore the coverage of split conformal prediction under
distribution shift, using only unlabelled target data. This document fixes the settings, methods, outcomes,
hypotheses and tests before E4 is run.

## 1. Status of data and analyses at registration

- **Predictions exist** for every E4 setting (runs R1 and R2). They are fixed by the SHA-256 manifest
  `results/predictions/manifest.csv` (file SHA-256 `a2164af418549a318f1edc46819fb0a5c0d7f5781c89a1e786e109de09444ac8`).
- **Analyses already done** (results in this repository): E1 and E1b (coverage without shift matches the exact
  finite-sample law in all 189 settings and 540 fresh-seed settings), E2 (published QTC and ECP numbers reproduced,
  22 of 22 gates) and E3 (damage to uncorrected split conformal prediction under shift).
- **Overlap with E4, disclosed.** E2 ran QTC (QTC, QTC-T, QTC-S) and ECP (1 and 2) with ResNet-50 at α = 0.1 on
  ImageNet-V2, -Sketch, -R and -A. It used 25,000-image calibration halves, the whole target as both adaptation and
  evaluation set, and the papers' label protocols. The hypotheses below were written after seeing E2 and E3.
- **Not yet seen:** any label-free method on the other three image models, on any tabular dataset, any
  pseudo-calibration or weighted conformal prediction, and anything under the E4 design (section 4). The E4 code
  (`e4_label_free.py`) will be tested on synthetic data only before its single run on the real predictions.

## 2. Research questions

1. Do label-free methods restore the coverage that shift removes?
2. Where they do not, how far short do they fall, and at what set-size cost?
3. Does the change in the model's calibration explain when QTC fails?
4. Do the methods do harm where shift causes no damage?

## 3. Settings

E4 has 25 model–shift settings. "Damaged" means Holm-significant under-coverage in E3 (analysis A, LAC score,
α = 0.1); "severe" means ImageNet-Sketch, -R and -A.

| Source → target | Models | Classes | Source holdout | Target | Damaged in E3 |
|---|---|---|---|---|---|
| ISOLET: isolet1-4 → isolet5 (new speakers) | XGBoost, LightGBM, MLP | 26 | 1,872 | 1,559 | 0 of 3 |
| HAR: 21 → 9 new subjects | XGBoost, LightGBM, MLP | 6 | 2,220 | 2,947 | 3 of 3 |
| Online Shoppers: Feb-Oct → Nov-Dec | XGBoost, LightGBM, MLP | 2 | 2,282 | 4,725 | 3 of 3 |
| ImageNet val → ImageNet-V2 (matched frequency) | ResNet-50, ViT-B/16, ConvNeXt-T, CLIP ViT-B/16 (zero-shot) | 1,000 | 50,000 | 10,000 | 4 of 4 |
| ImageNet val → ImageNet-Sketch | same four | 1,000 | 50,000 | 50,889 | 4 of 4 |
| ImageNet val (200 classes) → ImageNet-R | same four | 200 | 10,000 | 30,000 | 4 of 4 |
| ImageNet val (200 classes) → ImageNet-A | same four | 200 | 10,000 | 7,500 | 4 of 4 |

So 22 settings are damaged, 3 are undamaged (ISOLET) and 12 are severe. ImageNet-R and -A use the 200-class task
of E1 and E3: calibration on the ImageNet validation images of those 200 classes, softmax over the 200 classes.

## 4. Design of one trial

Each setting has 100 trials, paired across methods, scores and models.

- **Source.** The holdout is split in half by E1 split *r* (the same splits as E1 and E3). The **calibration half**
  gives the labelled calibration scores. The other half, the **fitting half**, is used only where a method needs
  extra source data: the source side of the domain classifier, and the tuning step of source-tuned
  pseudo-calibration.
- **Target.** In each trial the target is split at random into two halves. The **adaptation half** is the
  unlabelled target sample given to the methods. The **evaluation half** is used only to measure the result.
- **Randomness.** APS and RAPS use the random draws of E1 and E3. All other seeds derive from base seed 0 through
  `cpshift.stable_seed`, for example `stable_seed(0, dataset, target, "e4-halves", r)` for the target halves.
- **Target labels** are used only by the oracle (on the adaptation half) and for evaluation (on the evaluation
  half). No method sees them, and nothing is tuned on them.

## 5. Methods

All choices are fixed here. The conformal quantile is the ⌈(n+1)(1−α)⌉-th smallest calibration score
(+∞ if that exceeds n), as in E1 to E3.

| Method | Score | What it does | Fixed choices |
|---|---|---|---|
| Split CP (uncorrected baseline) | LAC, APS, RAPS, margin | Conformal quantile of the calibration-half scores | none |
| **QTC** (primary); QTC-T, QTC-S | LAC, APS, RAPS | Picks the miscoverage level β from source and target confidence quantiles ([Yilmaz & Heckel](https://arxiv.org/abs/2210.04166), eqs. 5-9); QTC uses min(β_T, β_S) | Confidence = largest predicted probability; source = calibration half, target = adaptation half |
| **ECP-1**, **ECP-2** | LAC | Keeps label y if p_y(x)·f(u) ≥ τ, with f(u) = max(1, u)^p and u the (1−α)-quantile of adaptation-half entropies in nats ([Kasa et al.](https://arxiv.org/abs/2406.01416)) | p = 1 and p = 2 (our reading of the "quadratic" variant, confirmed against the published numbers in E2) |
| PC-hard; **PC-ST** (primary) | Negative logit margin | Conformal quantile of adaptation-half scores at pseudo-labels; PC-ST uses a uniform random label wherever entropy > u ([Siahkali, Verma & Gupta](https://arxiv.org/abs/2602.14913)) | u = the largest of 101 entropy quantiles of the fitting half whose pseudo-calibrated coverage on the fitting half is ≥ 1−α (their Algorithm 1) |
| **WCP** (weighted CP) | LAC, APS, RAPS | Per-point weighted quantile ([Tibshirani et al. 2019](https://arxiv.org/abs/1904.06019)) with w = dQ/dP from a domain classifier | Logistic regression on standardized features, C = 1, trained on fitting half (0) vs adaptation half (1); w = odds × n_fit / n_adapt, clipped to [10⁻³, 10³]. Features: tabular = input features; images = the 10 largest predicted probabilities (sorted) and the predictive entropy |
| Oracle (reference, not a competitor) | LAC, APS, RAPS, margin | Split CP calibrated on the labelled adaptation half | none |

RAPS uses λ = 0.01 and k_reg = 1. Levels α ∈ {0.1 (primary), 0.05, 0.2}. A threshold of +∞ gives the full label
set; such trials are kept, counted and reported.

Two consequences follow from the definitions and are stated in advance:

1. **One curve for threshold methods.** With LAC, split CP, QTC, ECP-1, ECP-2 and the oracle all output sets
   {y : 1 − p_y(x) ≤ t}; only t differs. Coverage and mean set size both increase with t. So these methods are
   compared on coverage, and set size is reported as the cost. Set size is compared across scores and for WCP,
   whose threshold varies from point to point.
2. **Built-in limits.** PC-hard sets hold at most the top-1 label, so its coverage cannot exceed top-1 accuracy.
   ECP equals split CP whenever the (1−α)-quantile of target entropy is at most 1 nat; with two classes this always
   holds (ln 2 < 1).

## 6. Outcomes

- **Per trial** (on the evaluation half): coverage (share of points whose true label is in the set), mean set size,
  and whether the threshold was infinite.
- **Per setting** (method, score, α): **C̄**, the mean coverage over the 100 trials (the primary outcome); S̄, the
  mean set size; R = S̄ / S̄ of the oracle with the same score; the 2.5th-97.5th percentiles over trials; and the
  share of infinite thresholds.
- **Classification** at level 1−α: *restored* if C̄ ≥ 1−α−0.02; *over-covering* if C̄ > 1−α+0.02. The tolerance
  0.02 is the coverage tolerance of the E2 gates.
- **Primary configuration:** α = 0.1; LAC for split CP, QTC, ECP and WCP; the margin score for PC, compared with
  split CP using the margin score.

## 7. Hypotheses and tests

**H1. Improvement.** Over the 22 damaged settings, each of QTC, ECP-1, ECP-2, PC-ST and WCP raises coverage above
uncorrected split CP with the same score.
*Statistic:* the mean over settings of ΔC = C̄(method) − C̄(split CP).
*Test:* one-sided exact sign-flip permutation test over the 22 settings (all 2²² sign patterns).
PC-hard is not tested (consequence 2) and is reported descriptively.

**H2. No repair of severe shift.** Every method restores coverage in at most 5 of the 12 severe settings.
*Judged by:* the count per method, with an exact 95% binomial interval. Supported if every method meets it.

**H3. Calibration change explains QTC.** Across all 25 settings, QTC's coverage error C̄(QTC) − (1−α) rises with
the change in the calibration gap

    Δcal = (acc_T − conf_T) − (acc_S − conf_S),

where acc is top-1 accuracy and conf the mean largest predicted probability, on the whole target (T) and the
source holdout (S). A target on which the model grows more overconfident (Δcal < 0) should leave QTC under-covering.
*Statistic:* Spearman ρ. *Test:* one-sided permutation test with 100,000 permutations; predicted ρ > 0.

**H4. No harm without damage.** On the 3 undamaged settings, every method keeps C̄ ≥ 1−α−0.02 and
S̄ ≤ 1.25 × S̄ of split CP with the same score. Supported if every method meets both.

**Multiplicity.** H1 (5 tests) and H3 (1 test) form one family, corrected by Holm's method at a family-wise 5%.
H2 and H4 are predictions judged by their stated counts, without p-values.

## 8. Sensitivity analyses

These are reported next to the confirmatory results.

- H1 and H2 excluding the 4 ResNet-50 image settings seen in E2.
- H1 at dataset level, since settings share models and datasets: the mean ΔC over the models of each damaged shift
  (6 values: HAR, Online Shoppers, V2, Sketch, R, A), with an exact one-sided sign test.
- All analyses at α = 0.05 and 0.2, and with APS and RAPS, labelled secondary.

## 9. Exploratory analyses

Labelled as exploratory in the paper:

- QTC-T and QTC-S; ECP-1 against ECP-2.
- WCP on tabular data with the image-style predictive features.
- Weight diagnostics (effective sample size).
- Per-class coverage for classes with at least 10 evaluation points.
- Coverage-size curves.
- Gains against the drop in accuracy.
- Anything else, clearly marked.

## 10. Data handling and deviations

- No setting or trial is excluded. A prediction file that fails validation stops the run. A method that errors or
  returns non-finite results in a setting is reported as a failure there, not dropped.
- E4 is run once on the real predictions. If a bug forces a re-run, both runs and the fix are reported.
- Any deviation from this plan is listed in the paper with its date, reason and effect, and recorded in this
  repository.

## 11. Reproducibility

- **Code:** this repository. The E4 script and notebook are added before the run; the executed notebook goes to
  `runs/`.
- **Inputs:** the Kaggle notebook "Predictions of runs R1 and R2", fixed by the manifest hash in section 1.
- **Seeds and software:** base seed 0 throughout; library versions are recorded in the run log.

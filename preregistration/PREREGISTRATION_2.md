# Pre-registration 2: label-free conformal recalibration (C1–C5)

6 December 2026, Muhammad Uzzam

*This is a copy of the plan registered at [osf.io/584gf](https://osf.io/584gf). Section 13 was added after the registration and is not part of it. The author's email address is left out of this copy.*

This plan fixes the settings, methods, outcomes, hypotheses and tests of every remaining confirmatory analysis before any of them is run. That covers E4b to E12 and the novelty claims N1 to N3, run as C1 to C5. Every definition of pre-registration 1 (E4, [osf.io/672jr](https://osf.io/672jr)) still applies unless this plan changes it.

**Project:** label-free-conformal-benchmark, *When does label-free conformal recalibration work? A cross-modality stress test under distribution shift*

**Author:** Muhammad Uzzam, independent researcher

## 1. Status of data and analyses at registration

All predictions already exist, but no conformal analysis has touched the new settings.

- **Predictions exist for every setting.** They come from 16 verified runs, each fixed by a SHA-256 manifest (section 11).
- **Already analysed (disclosed):**
  - E1 and E1b.
  - E2: QTC and ECP reproduced.
  - E3: uncorrected split CP (conformal prediction) on the tabular data, and on ImageNet-V2, -Sketch, -R and -A for ResNet-50, ViT-B/16, ConvNeXt-T and CLIP ViT-B/16.
  - E4: QTC, ECP-1, ECP-2, PC-hard, PC-ST and WCP on its 25 settings.
- **Already seen, but with no conformal analysis (disclosed):**
  - top-1 accuracy of every model on every source and target set;
  - mean confidence of the 18 G7 models and the 4 LLMs (large language models);
  - MMLU accuracy per category and subject;
  - ImageNet-C accuracy per distortion and severity, including two known reversals: snow and elastic transform are easier at severity 3 than at severity 2 for every model.
- **Not yet seen:**
  - any conformal quantity on the 18 G7 models, CatBoost, training seeds 1 and 2, ImageNet-C, iWildCam, RxRx1, Amazon, CivilComments or MMLU (coverage, set size, threshold, entropy quantile, set agreement);
  - any result of SFCP, Conf-OT, LS-CP, Mondrian split CP or ALine-CP;
  - any analysis of E5 to E12 or N1 to N3.
- **Code.** The C1 to C5 code is tested on synthetic data only, before its single run on the real predictions.
- **Timing of the hypotheses.** They were written after seeing E1 to E4 and the accuracies above. A prediction that carries an E4 result to new settings is labelled a replication. It is tested only on settings E4 did not use.
- **Known issue (disclosed).** In R1b, the HAR MLP control agreed with R1 on 96–97% of predictions, below its gate, because of floating-point differences between machines. So every R1 model uses R1's own seed-0 files. R1b supplies only CatBoost and seeds 1 and 2.

## 2. Research questions

| Analysis | Question |
| --- | --- |
| E4b | Do the E4 conclusions hold for two more methods (SFCP, Conf-OT)? Do they hold for natural shifts in wildlife photos, cell microscopy, product reviews, online comments and LLM question answering? |
| E5 | Do the methods do harm when there is no shift? |
| E6 | Under pure label shift, which methods restore coverage? |
| E7 | How does each method's repair change as the shift grows more severe? |
| E8 | How many unlabelled target points do the methods need, and how many labelled target points match them? |
| E9 | If only the model's confidence changes, does each method's coverage move with it? |
| E10 | When a method restores overall coverage, are single classes or groups still under-covered? |
| E11 | Can label-free signals warn that coverage has failed? |
| E12 | On simulated shifts with a known mechanism, do the methods behave as their built-in limits predict? |
| N1 | Does each method's built-in limit decide when it can work? |
| N2 | Can a model's coverage under shift be predicted from its in-distribution accuracy across models ("coverage on the line")? |
| N3 | Can agreement between models recalibrate conformal prediction without labels? |

## 3. Settings

The analyses use 496 settings in eight groups of real data, plus 24 simulated settings.

"Damaged" means what it meant in E4: under-coverage of uncorrected split CP that is significant after Holm correction. It is judged with the LAC score, at α = 0.1, by E3's exact test with the whole source holdout as calibration set. For new settings, this test is the first step of the run that uses them and comes before any method. Its Holm family is the settings of one group.

| Group | Source → target | Models | Classes | Settings | Trials |
| --- | --- | --- | --- | --- | --- |
| A. E4 | the 25 E4 settings (pre-registration 1, section 3) | as in E4 | 2 to 1,000 | 25 | 100 |
| A+. CatBoost | ISOLET, HAR, Online Shoppers, as in E4 | CatBoost (R1b, seed 0) | 26, 6, 2 | 3 | 100 |
| B. ImageNet, 22 models | ImageNet val → V2, Sketch; ImageNet val (200 classes) → R, A | 17 models trained on ImageNet-1k only; 5 trained with extra data (RegNetY-16GF and ViT-B/16 with SWAG pre-training; zero-shot CLIP RN50, ViT-B/32 and ViT-B/16) | 1,000 or 200 | 88 | 25 |
| C. ImageNet-C | clean ImageNet val → the same task under 15 distortions × 5 severities | ResNet-50, ViT-B/16, ConvNeXt-T, CLIP ViT-B/16 | 1,000 | 300 | 25 |
| D. WILDS images | iWildCam: ID val + ID test → OOD val + OOD test (new camera locations); RxRx1: ID test → OOD val + OOD test (new experimental batches) | official WILDS ERM, deepCORAL, IRM and groupDRO models | 182 or 1,139 | 8 | 100 |
| E. WILDS text | Amazon: ID val + ID test → OOD val + OOD test (new reviewers); CivilComments: validation → test | the same four | 5 or 2 | 8 | 100 |
| F. MMLU | leave one category out: test questions of three categories → test questions of the fourth (STEM, humanities, social sciences, other) | Qwen3-4B-Base, Qwen3-1.7B-Base, Phi-4-mini-instruct, Falcon3-3B-Base | 4 | 16 | 100 |
| G. No shift | one in-distribution pool split into source and target: ImageNet val (R2's 4 models); the ISOLET, HAR and Online Shoppers source holdouts (4 models each); iWildCam ID; RxRx1 ID test; Amazon ID; CivilComments validation; each MMLU category (4 LLMs) | as above | 2 to 1,139 | 48 | 100 |
| H. Simulated | Gaussian classes under a shift with a known mechanism (E12) | the Bayes classifier, and the same made overconfident | 2, 10, 100 | 24 | 1,000 replications |

Groups B and C use only part of the full grid, to fit within the 7.5-hour run limit:

- 25 trials (r = 0 to 24) instead of 100;
- α = 0.1 only;
- the LAC and APS scores only, plus the margin score for pseudo-calibration (PC).

With target evaluation halves of 3,750 points or more, the standard error of their mean coverage C̄ stays below 0.002.

## 4. Design of one trial

Every trial follows E4's design (pre-registration 1, section 4), with the group-specific rules below.

**The E4 design:**

- Each setting has 100 trials, paired across methods, scores and models.
- The source holdout is split into two halves:
  - the **calibration half**, which gives the labelled scores;
  - the **fitting half**, used only where a method or design needs extra source data.
- The target is split into two halves:
  - the **adaptation half**: unlabelled, and the only target data the methods see;
  - the **evaluation half**: used only to measure the result.
- Target labels are used only by the oracle and for evaluation.

**Group-specific rules:**

- **New datasets** have no E1 splits. Their source halves come from `stable_seed(0, dataset, "c-source-halves", r)`, and their target halves from `stable_seed(0, dataset, target, "c-target-halves", r)`.
- **Group B** uses E4's splits. The G7 models were run on the same images, with the same ids, as R2's models. So trial r splits identical images for all 22 models.
- **Group C** keeps every image on one side of a trial:
  1. E1 split r divides ImageNet val into half 1 and half 2.
  2. The calibration half is the clean-control predictions of half 1.
  3. Half 2 is split at random into two equal parts: a fitting part (clean predictions) and a target part (distorted predictions).
  4. The target part is split into adaptation and evaluation halves.
- **Group F**: the source pool is the test questions of the three source categories, and the target is the test questions of the held-out category. Validation questions are not used.
- **Group G**: the pool's calibration half is E1 split r where it exists, and otherwise follows the rule for new datasets. The other half is split at random into equal fitting and target parts. The target part is then split into adaptation and evaluation halves.

E6, E8 and E9 also change the target. Their changes are described with their hypotheses (section 7).

## 5. Methods

This plan keeps every E4 method unchanged and adds five, with all their choices fixed here.

The E4 methods are split CP, QTC (with QTC-T and QTC-S), ECP-1, ECP-2, PC-hard, PC-ST, WCP and the oracle. They stay exactly as in pre-registration 1, section 5, including:

- the conformal quantile rule;
- WCP's features;
- the treatment of infinite thresholds.

| Method | Score | What it does | Fixed choices |
| --- | --- | --- | --- |
| **SFCP** ([Angelman et al. 2025](https://proceedings.mlr.press/v266/angelman25a.html)) | LAC, APS, RAPS | Split CP calibrated on the adaptation half, using the model's top-1 prediction as the label | Pseudo-labels are not filtered |
| **Conf-OT** ([Correia & Louizos 2025](https://arxiv.org/abs/2507.10425)) | LAC | Uses optimal transport between source and unlabelled target scores to estimate and correct the loss of coverage (their mitigation method) | The authors' code at a pinned commit if it is public; otherwise our implementation of the paper. Enters confirmatory tests only after passing its reproduction gate (section 10) |
| **LS-CP** (Podkopaev & Ramdas 2021) | LAC, APS, RAPS | Weighted CP for label shift: calibration point i gets weight w(yᵢ), and candidate label y gets w(y), where w(k) = π_T(k) / π_S(k) | π_S = class shares in the calibration half. π_T = the EM (expectation–maximization) estimate of Saerens et al. (2002) on the adaptation half, started at π_S and stopped when the change is below 10⁻⁸ or after 1,000 iterations. Weights clipped to [10⁻³, 10³] |
| **Mondrian split CP** (Vovk 2013) | LAC, APS, RAPS | One conformal quantile per class from the calibration half. It does not adapt, and serves as the label-shift reference | E4's quantile rule within each class, giving +∞ when a class has too few points |
| **ALine-CP** (new; N3) | LAC (primary), APS | Predicts target coverage at every threshold from agreement between models, then picks the threshold | Pool, grid and fit as below |

**ALine-CP in detail.** These choices are fixed:

- **Pool P:** the models of the same group with the same source and target. In group B, P is the 17 ImageNet-1k models.
- **Sets at threshold t:** Cᵢ(x; t) = {y : pᵢ(y|x) ≥ t} for LAC, and {y : APS score ≤ t} for APS, using E4's random draws.
- **Grid:** 400 values of t, log-spaced in [10⁻⁵, 1] for LAC and evenly spaced in [0, 1] for APS.

For model i, ALine-CP then works in five steps:

1. On the calibration half (labelled), compute the source coverage c_S(i, t) of model i at each t.
2. For every ordered pair of distinct models (j, k) in P, compute the set agreement g(j, k, t). This is the share of points whose top-1 label under model k lies in Cⱼ(x; t). It is computed twice: on the calibration half (g_S) and on the adaptation half (g_T, which needs no labels).
3. At each t, fit a least-squares line Φ⁻¹(g_T) = a_t Φ⁻¹(g_S) + b_t over all pairs. Shares are clipped to [10⁻⁴, 1 − 10⁻⁴] first.
4. Predict target coverage as ĉ_T(i, t) = Φ(a_t Φ⁻¹(c_S(i, t)) + b_t).
5. Use the largest t on the grid with ĉ_T(i, t) ≥ 1 − α. If no t qualifies, use the smallest t.

This is agreement on the line (Baek et al. 2022) applied to prediction sets: set coverage plays the role of accuracy, and set agreement the role of agreement. Models outside P are recalibrated with P's lines; in group B these are the 5 extra-data models.

**Primary configuration.** α = 0.1. Every method uses LAC except PC, which uses the margin score. Each method is compared with split CP using the same score.

**Not tested, with reasons:**

- **EACP** (Kasa et al.) updates the network's weights at test time, but this study works from stored predictions. EACP remains the stretch analysis E14, outside this plan.
- **Transported conformal calibration** (Doula, ICML 2026) needs paired source–target observations, which no setting has.
- **LR-QR** (NeurIPS 2025) learns from high-dimensional input representations, which are not stored.

**Exploratory only:**

- **KMM-CP** (Laghuvarapu, Deb & Sun 2026), with WCP's features.
- **DS-CP** (Lin et al.) on group F, if its code is public when the run is built.

## 6. Outcomes

E4's outcomes stay as they are, and eight are added.

**Kept from E4 (pre-registration 1, section 6):**

- **Per trial:** coverage, mean set size, and whether the threshold was infinite.
- **Per setting:**
  - C̄, the mean coverage over trials (the primary outcome);
  - S̄, the mean set size;
  - R = S̄ / S̄ of the oracle with the same score;
  - the 2.5th to 97.5th percentiles over trials.
- **Classification:** *restored* if C̄ ≥ 1−α−0.02; *over-covering* if C̄ > 1−α+0.02.

**Added:**

| Outcome | Definition | Used in |
| --- | --- | --- |
| Efficiently restored | Restored, with R ≤ 1.5 (E4's exploratory cut-off) | E4b, N3, N5 |
| Shortfall | (1−α) − C̄ | E7 |
| Absolute error | \|C̄ − (1−α)\| per setting. MAE (mean absolute error) = the mean over trials of \|Cᵣ − (1−α)\| | E8, N3 |
| Δcal | (acc_T − conf_T) − (acc_S − conf_S), as in E4's H3 | E4b, E7 |
| f(u) | ECP's factor max(1, u)^p, with u from the adaptation half | E5, N1 |
| FUC | Share of under-covered classes: the share of eligible classes (or groups) whose coverage on a trial's evaluation half falls below the 5% quantile of Binomial(n_c, 1−α)/n_c, averaged over trials. A class is eligible if it has at least 10 evaluation points | E10 |
| Label equivalence n\*_L | The smallest n in {10, 20, 30, …} for which split CP calibrated on n labelled target points has an MAE no larger than the method's MAE. The oracle's MAE comes from E1's exact beta-binomial law, with the same evaluation-half size. If no n up to the adaptation-half size qualifies, n\*_L = "more than available" | E8 |
| AUROC | Area under the ROC curve of a label-free signal, for detecting failure (C̄ of split CP < 1−α−0.02). 95% intervals from a cluster bootstrap with 10,000 resamples, where a cluster is one dataset × model | E11 |

**Note on FUC.** If every class had exact coverage, FUC would be about 0.05 or less. The binomial reference ignores the randomness of calibration, so FUC ≥ 0.10 counts as an excess of under-covered classes. This matched reference follows pcpbench (Han & Qu 2026).

## 7. Hypotheses and tests

There are 24 tests with p-values in six Holm families, and the remaining predictions are judged by stated counts. These rules apply to every test below:

- Tests are one-sided unless stated.
- Sign-flip tests are exact for up to 22 units, and use 100,000 random sign patterns above that.
- A prediction marked **(count)** is judged by its stated rule, without a p-value.
- If fewer than 6 settings qualify for a test, the test is not run and the result is reported descriptively.

### E4b (run C2): more methods and natural shifts

**E4b-H1. New methods on the E4 settings.**

- *Prediction:* over the 22 damaged E4 settings, Conf-OT raises coverage above split CP.
- *Statistic and test:* those of E4's H1.
- *SFCP:* the same statistic, tested two-sided with no predicted direction.

**E4b-H2. Replication on natural shifts.**

- *Prediction:* over the damaged settings of groups A+, D, E and F, each of QTC, ECP-1, ECP-2, PC-ST and WCP raises coverage above split CP.
- *Statistic:* E4's H1 statistic. *Test:* a sign-flip test over these settings.

**E4b-H3. No method is both reliable and efficient (count).**

- *Prediction:* in the damaged settings of groups A+, D, E and F, every label-free method is efficiently restored in fewer than half of them. The methods are QTC, ECP-1, ECP-2, PC-hard, PC-ST, WCP, SFCP and Conf-OT.
- *Judged:* per method, with exact 95% binomial intervals.
- This turns E4's exploratory finding into a confirmatory one.

**E4b-H4. Replication of E4's H3.**

- *Prediction:* across all settings of groups A+, D, E and F, QTC's coverage error C̄(QTC) − (1−α) rises with Δcal.
- *Test:* Spearman ρ > 0, by a permutation test with 100,000 permutations.

**E4b-H5. No harm where there is no damage (count).**

- *Prediction:* in the undamaged settings of groups A+, D, E and F, every method except PC-hard and SFCP keeps C̄ ≥ 1−α−0.02 and S̄ ≤ 1.25 × S̄ of split CP. This is E4's H4 rule.
- PC-hard and SFCP are excluded because of their built-in limits (N1-1, N1-2).

*Holm family:* E4b-H1 (2 tests), E4b-H2 (5 tests) and E4b-H4 (1 test).

### E5 (run C1): harm without shift, group G

**E5-H1. No harm (count).**

- *Prediction:* QTC, PC-ST and WCP keep C̄ ≥ 1−α−0.02 and S̄ ≤ 1.25 × S̄ of split CP in every no-shift setting.
- *Basis:* without shift, QTC's source and target quantiles agree, PC-ST's tuning on the fitting half is valid, and WCP's weights are close to 1.

**E5-H2. ECP acts even without shift (count).**

- *Prediction:* in the no-shift settings where ECP-1's mean f(u) is at least 2, ECP-1 has S̄ > 1.25 × S̄ of split CP in at least 90% of them. The same holds for ECP-2 with its own f(u).
- *Basis:* ECP's factor depends on how much entropy the target has, not on how much it changed from the source (N1).

**E5-H3. Pseudo-labels under-cover without shift (count).**

- *Prediction:* SFCP (LAC) has C̄ < 1−α−0.02 in every no-shift setting whose top-1 accuracy on the source holdout is below 0.85.
- *Basis:* SFCP's sets lie inside the oracle's (N1-2), and pseudo-labels make the scores too small wherever the model errs.

*Reported without a prediction:* ECP where f(u) < 2, Conf-OT, LS-CP and Mondrian split CP.

### E6 (run C1): label shift

**Design.**

- *Synthetic settings:* group G's ImageNet (4), tabular (12) and Amazon (4) settings. In each trial, the target part is resampled before it is halved:
  1. The *hard classes* are the half of the classes (rounded up) with the lowest coverage of split CP on the fitting half, with ties broken by class index. No target label is used to choose them.
  2. Every target point of a hard class is kept. Every other point is kept with probability 1/r, for r ∈ {2, 5, 10}.
  3. This gives 60 synthetic label-shift settings.
- *Natural case:* Online Shoppers (groups A and A+, 4 models), because E3 traced its damage to a change in the class mix.

**E6-H1. Positive control (count).**

- *Prediction:* Mondrian split CP is restored in every synthetic setting.
- *Basis:* coverage within every class implies coverage under any label shift.

**E6-H2. Label-shift weighting (count).**

- *Prediction:* LS-CP is restored in at least 75% of the synthetic settings.

**E6-H3. Online Shoppers (count).**

- *Prediction:* LS-CP is restored for at least 3 of the 4 Online Shoppers models.

*Reported without a prediction:* split CP (a manipulation check, where under-coverage is expected) and every method built for covariate shift.

### E7 (runs C4 and C5): dose–response on ImageNet-C, group C

**Units:** the 60 series of one distortion and one model, each with severities 1 to 5.

**E7-H1. LAC fails silently.**

- *Prediction:* split CP's mean set size falls with severity under LAC, and rises under APS.
- *Statistic:* the mean over series of Spearman ρ(severity, S̄).
- *Test:* a sign-flip test over the 60 series. Predicted ρ < 0 for LAC and ρ > 0 for APS (2 tests).

**E7-H2. Repair does not keep up.**

- *Prediction:* for each of QTC, ECP-1, ECP-2 and WCP, the shortfall rises with severity: the mean over series of ρ(severity, shortfall) is above 0. For PC-ST, R rises with severity: mean ρ > 0.
- *Test:* sign-flip tests over the 60 series (5 tests).

**E7-H3. Replication of E4's H3.**

- *Prediction:* across the 300 settings, ρ(Δcal, C̄(QTC) − (1−α)) > 0.
- *Test:* a permutation test with 100,000 permutations.

*Holm family:* the 8 E7 tests.

### E8 (run C3): sample size, the 22 damaged E4 settings

**Design.** The adaptation half is subsampled to m ∈ {50, 100, 200, 500, 1,000, 2,000, all} points. The subsamples are nested, with a seed per trial. The evaluation half does not change.

**E8-H1. Stability (count).**

- *Prediction:* for each method, |C̄(m = 500) − C̄(all)| ≤ 0.01 in at least 90% of the 22 settings.

**E8-H2. A few labels match label-free methods (count).**

- *Prediction:* for each label-free method, the median n\*_L over the 22 settings is at most 200.

*Also reported:* the trial-to-trial standard deviation of coverage against m.

### E9 (run C1): a change in confidence alone

**Design.**

- *Settings:* group G's ImageNet (4), ISOLET (4), HAR (4), Amazon (4) and MMLU (16) settings, 32 in all.
- *Change:* the target logits are divided by a temperature T ∈ {0.5, 0.71, 1, 1.41, 2}. For tabular models, the log-probabilities are used as logits.
- The source is unchanged and top-1 labels do not change, so only the model's confidence on the target moves.

**E9-H1. Methods follow the confidence change.**

- *Prediction:* for each of QTC, ECP-1, ECP-2 and PC-ST, C̄ rises with T.
- *Statistic:* the mean over the 32 settings of Spearman ρ(T, C̄).
- *Test:* a sign-flip test over settings (4 tests).
- *Basis:* E4's H3 found that QTC errs in the direction of the calibration change. The identification results (Han et al. 2026; Moussa 2026) imply that unlabelled data cannot tell a change in confidence from a change in difficulty.

**Positive control (count).** The oracle is restored at every T in every setting.

*Reported without a prediction:* split CP, WCP, SFCP and Conf-OT.

*Holm family:* the 4 E9-H1 tests.

### E10 (run C5): classes and groups

**Settings:** the damaged settings of groups A, A+, D and E that have at least 5 eligible classes. For CivilComments, its 16 groups take the place of classes.

**E10-H1. Hidden class failures (count).**

- *Prediction:* for every label-free method, FUC ≥ 0.10 in at least 75% of the settings where that method is restored.
- *Basis:* Han et al. (2026) and pcpbench (Han & Qu 2026).

**E10-H2. Calibrating per class on the source helps.**

- *Prediction:* Mondrian split CP has a lower FUC than split CP.
- *Statistic:* the mean over settings of ΔFUC, predicted < 0. *Test:* a sign-flip test (1 test).

### E11 (run C5): warning signals

**Units:** every setting of groups A, A+, B, C, D, E and F.

**Failure:** C̄ of split CP below 1−α−0.02, judged for LAC and APS separately.

**Signals.** All are computed without labels, from the source halves and the adaptation half:

- S1: the drop in mean confidence;
- S2: the rise in mean entropy;
- S3: the AUC of WCP's domain classifier, with 5-fold cross-validation;
- S4: the relative change in mean LAC set size;
- S5: the same for APS;
- S6: the rise in top-1 disagreement with the other models of the group.

**E11-H1. Silent failure (count).**

- *Prediction:* S4 has AUROC ≤ 0.60 for LAC failure, and S5 has AUROC ≥ 0.75 for APS failure.

**E11-H2. Confidence gives warning (count).**

- *Prediction:* S1 has AUROC ≥ 0.80 for LAC failure.

**E11-H3. Agreement gives better warning.**

- *Prediction:* AUROC(S6) > AUROC(S1) for LAC failure.
- *Test:* a one-sided cluster-bootstrap test with 10,000 resamples (1 test).
- *Basis:* agreement on the line.

*Precision caveat:* if fewer than 10 settings do not fail, the AUROC is reported with a warning about its precision.

### E12 (run C3): simulated mechanisms, group H

**Data.**

- K Gaussian classes in 10 dimensions with equal covariance, for K ∈ {2, 10, 100}.
- n = 2,000 points each for calibration, adaptation and evaluation, with 1,000 replications.
- *Classifiers:* the source Bayes posterior, and the same posterior made overconfident with temperature 0.5.

**Shifts with a known ground truth:**

- *covariate shift:* an exponential tilt of x, with p(y|x) fixed and the density ratio known;
- *label shift:* class shares redrawn from a Dirichlet(1) distribution;
- *concept twins:* two targets with the same p(x) but different p(y|x);
- *confidence only:* temperature 0.5 applied to the target.

**Checks.** "Restored" here means C̄ ≥ 1−α minus 3 Monte Carlo standard errors. Any failed check is reported as a bug or a wrong derivation.

- WCP with the true density ratio is restored under covariate shift.
- LS-CP with the true weights, and Mondrian split CP, are restored under label shift.
- ECP equals split CP when K = 2.
- PC-hard coverage never exceeds top-1 accuracy.
- On concept twins, every label-free method gives the same sets on both twins. So no label-free method is restored on both twins when the twins' oracle thresholds differ.

*Also reported:* every method, with estimated quantities, under every shift.

### N1 (all runs; checked in C5): built-in limits

**Identities.** These are checked in every trial of every run, and any violation is a bug:

- **N1-1. PC-hard:** coverage ≤ top-1 accuracy on the evaluation half.
- **N1-2. SFCP with LAC:** every SFCP set lies inside the oracle's set from the same adaptation half. This holds because 1 − p_max(x) ≤ 1 − p_y(x) at every point.
- **N1-3. ECP:**
  - It equals split CP when u ≤ 1, and always contains split CP's set.
  - It contains the oracle's set exactly when f(u) ≥ τ_S/τ_O, where τ_S and τ_O are split CP's and the oracle's probability thresholds.
  - Since f(u) ≤ max(1, ln K)^p, ECP can never contain the oracle's set when τ_S/τ_O > max(1, ln K)^p.

**Predictions.**

- **N1-P1 (count).** Over all damaged settings, whether ECP is restored agrees with whether its median trial has f(u) ≥ τ_S/τ_O, in at least 90% of settings.
- **N1-P2 (count).** Where the domain classifier's mean AUC is at most 0.6, |C̄(WCP) − C̄(split CP)| ≤ 0.01 in at least 90% of settings.
- QTC's limit is tested by E4b-H4, E7-H3 and E9-H1.

### N2 (run C5): coverage on the line, group B

**N2-H1. Coverage on the line (count).**

- *Prediction:* for split CP (LAC), across the 17 ImageNet-1k models, the line Φ⁻¹(C̄_T) = a Φ⁻¹(acc_ID) + b has R² ≥ 0.80 on each of ImageNet-V2, -Sketch and -R.
- acc_ID is top-1 accuracy on ImageNet val, on the 200-class task for -R and -A.
- ImageNet-A is reported without a prediction.

**N2-H2. Set size on the line (count).**

- *Prediction:* for APS, log S̄_T is linear in log S̄_ID across the same models, with R² ≥ 0.80 on V2, Sketch and R.
- S̄_ID is the mean APS set size on the fitting half.

**N2-H3. Zero-shot CLIP lies above the line (count).**

- *Prediction:* the 3 zero-shot CLIP models lie above the N2-H1 line in at least 7 of their 9 model–shift pairs on Sketch, R and A.
- *Basis:* CLIP's effective robustness, and E3, where zero-shot CLIP lost the least coverage.

**Reported without a prediction:**

- slopes, intercepts and R², with 95% bootstrap intervals over models;
- the set-agreement lines against the coverage lines at each threshold;
- the LLMs (4 models) and the tabular models (12 per dataset, whose accuracies differ by less than 1 point across seeds), described only, because so few models or so narrow an accuracy range make a fitted line uninformative. Lee (2026) reports the tabular contrast.

### N3 (run C5): agreement-based recalibration, group B

ALine-CP is fully specified in section 5 and will not change after any N2 result.

**N3-H1. More accurate than QTC.**

- *Prediction:* over the damaged settings of the 17 ImageNet-1k models, ALine-CP has a smaller absolute error than QTC.
- *Statistic:* the mean over settings of |C̄(QTC) − 0.9| − |C̄(ALine-CP) − 0.9|, predicted > 0. *Test:* a sign-flip test.

**N3-H2. Efficiently restored more often than QTC.**

- *Test:* an exact one-sided McNemar test, on the settings where exactly one of the two is efficiently restored.

**N3-H3 (count).**

- *Prediction:* ALine-CP is efficiently restored in at least half of those settings.

**N3-H4 (count).**

- *Prediction:* for the 3 CLIP models, ALine-CP over-covers in at least 7 of 9 model–shift pairs on Sketch, R and A.
- *Basis:* these models lie above the line (N2-H3), so the line under-predicts their coverage.

*Holm family:* N3-H1 and N3-H2.

*Exploratory:* ALine-CP on groups C to F and on the tabular models, where pools are small or accuracy ranges are narrow.

### N5 (run C5): the decision guide

The procedure is fixed now, with no prediction about the guide's content.

- **Candidates:** every label-free method.
- **Inputs:** label-free observables only: the number of classes, the modality, f(u), and signals S1 to S6.
- **Rule:** a decision tree of depth at most 2 that picks the method with the most efficiently restored settings. It is built on all groups but one and tested on the held-out group, rotating over groups A to F.
- **N5-P (count):** on the held-out groups, the guide's choice is efficiently restored at least as often as the single best method chosen on the other groups.

### Multiplicity

Holm's method controls the family-wise error rate at 5% within each family above:

| Family | Tests |
| --- | --- |
| E4b | 8 |
| E7 | 8 |
| E9 | 4 |
| E10 | 1 |
| E11 | 1 |
| N3 | 2 |
| **Total** | **24** |

As a sensitivity analysis, all 24 tests are also corrected together.

## 8. Sensitivity analyses

These are reported next to the confirmatory results:

- **Dataset level.** A dataset-level version of every sign-flip test: the mean over models for each shift, with an exact sign test, as in E4.
- **Other levels and scores.** All analyses at α = 0.05 and α = 0.2, and with APS and RAPS, for the groups with 100 trials. These are labelled secondary.
- **Training seeds.** Tabular results repeated with training seeds 1 and 2 (R1b).
- **E7 dose.** E7 repeated with the drop in accuracy as the dose, and again without snow and elastic transform.
- **Leave one group out.** E4b and E11 repeated, leaving out each group in turn.
- **One correction.** All 24 p-value tests corrected together with Holm's method.

## 9. Exploratory analyses

These are labelled as exploratory in the paper:

- KMM-CP;
- DS-CP on MMLU;
- QTC-T and QTC-S;
- ECP-1 against ECP-2;
- ALine-CP outside group B;
- shifts between single MMLU subjects;
- the worst-group coverage of every method on CivilComments;
- coverage–size curves;
- anything else, clearly marked.

## 10. Data handling and deviations

**As in pre-registration 1, section 10:**

- No setting or trial is excluded.
- A prediction file that fails its manifest check stops the run.
- A method that errors, or returns non-finite results, is reported as a failure in that setting, not dropped.
- Each analysis runs once on the real predictions. If a bug forces a re-run, both runs and the fix are reported.

**Conf-OT reproduction gate.**

- Before Conf-OT is used, it must reproduce the paper's reported coverage within 0.02 (the E2 tolerance). The check uses every reported configuration that our predictions can match: the same model and the same distortion or dataset.
- If none can be matched, or the gate fails, Conf-OT is reported as not reproduced and enters no confirmatory test.

**Runs.**

- The way analyses are split into runs C1 to C5 may change to fit the 7.5-hour limit; the analyses themselves do not.
- Confirmatory trial counts are never reduced. A run that cannot finish in time is split into two.

**Deviations.** Every deviation is listed in the paper with its date, reason and effect, and recorded in the repository.

## 11. Reproducibility

- **Code.** This repository. Each C run's script and notebook are added before the run, and the executed notebook goes to `runs/`.
- **Seeds and software.** Base seed 0 throughout; library versions are recorded in each run log.
- **Inputs.** The prediction files are fixed by the manifests below. The hashes are of the manifest files themselves. The R1 and R2 hash is the one registered in pre-registration 1.

| Runs | Manifest | SHA-256 of the manifest |
| --- | --- | --- |
| R1, R2 | `results/predictions/manifest.csv` | `a2164af418549a318f1edc46819fb0a5c0d7f5781c89a1e786e109de09444ac8` |
| G1 | `results/imagenet_c_noise/manifest.csv` | `78f7b7ff661b5772d1f40a3cbc5db13f6b82c41e10c4d1d3abf4f7f9b6c99552` |
| G2 | `results/imagenet_c_blur/manifest.csv` | `a5211ab4b7c3bdaf7e2879a650b543e8bbfb9bf0692e77a95ebe294ce042a1bd` |
| G3 | `results/imagenet_c_weather/manifest.csv` | `59493acf5c103046b7669a0c121afa15d8011a469930040d71f007fa2b4ccd1a` |
| G4 | `results/imagenet_c_digital/manifest.csv` | `d868bb227f9fce280ad8ad693fcd6aab322db9dccb1eacf800545820e3f9a657` |
| G5 | `results/wilds/manifest.csv` | `d21e52acb35d0492f9ba83927aa14a6de09c96015b79b383a3c5a63c0caef212` |
| G6 | `results/wilds_text/manifest.csv` | `94847f660e5208288ebcef09c5ac258b9df6ce76513ac5d210e797ef937e37c0` |
| G6b | `results/wilds_text_civil/manifest.csv` | `44bbbd916728687e05a59e2be8e2d5cab3f052f35c6aac0f3261020285134dce` |
| G7 | `results/image_models/manifest.csv` | `933ab60a3f15650d48703f05a06a6df58545adfc15c4e9e8097c8518874905a7` |
| G8 | `results/llm_mmlu/manifest.csv` | `9b7b2ae5ceb09b014cdd08dca1565498c10bef268b55b6ce930fabc9bdbe5ad3` |
| R1b | `results/tabular_seeds/manifest.csv` | `2f147e511e4e7142e66841e26ceacd1e63830eb54a0f1c84590f37a85676355b` |

## 12. Changes since pre-registration 1, and competing interests

**Changes.** These follow the literature re-check of 3 December 2026:

- **Methods:**
  - SFCP, LS-CP, Mondrian split CP and ALine-CP are added.
  - Conf-OT moves from the stretch analyses into the main set.
- **E10:** uses a matched reference, following pcpbench (Han & Qu 2026) and Han et al. (2026).
- **N1:** is stated as limits of each method. General impossibility results for label-free recalibration now exist (Han et al. 2026; Moussa 2026; Siahkali, Verma & Gupta 2026; Correia & Louizos 2025).
- **N4:** is stated as "to our knowledge, the first pre-registered cross-modality comparison of label-free conformal recalibration".

**Competing interests.**

- None. The author is not an author of any tested method.
- If an author of a tested method joins the paper, this will be declared, and this plan stays fixed.

## 13. Reporting notes and implementation choices (recorded 6 December 2026, before C1)

This section is not part of the OSF registration; sections 1–12 above are the registered text, unchanged. It records how results are worded and the implementation choices that sections 1–12 left open, fixed before C1, the first run of this plan. No setting, method, outcome, hypothesis, test or threshold changes. The choices are also in the C1 code, which runs once.

**Wording in results and the paper.** The registration says "harm"; results and the paper say "cost". The word covers both ways a method can cost something when there is no shift: lost coverage, and needlessly larger sets.

| Registered wording | Reported as |
| --- | --- |
| Do the methods do harm when there is no shift? | Do the methods cost coverage or efficiency when there is no shift? |
| E5: harm without shift | E5: the cost of recalibration without shift |
| E5-H1. No harm | E5-H1. No cost without shift |
| E4b-H5. No harm where there is no damage | E4b-H5. No cost where coverage is intact |

**Choices fixed before the first run:**

1. **E6 hard classes.** Split CP's coverage on the fitting part is measured with the LAC score at α = 0.1, the primary configuration. A class with no fitting point counts as easiest.
2. **Seeds of the new splits.** All seeds come from `stable_seed`, with base seed 0:
   - Group G, non-calibration half into fitting and target parts: `(dataset, "c-g-parts", r)`.
   - Group G, target part into adaptation and evaluation halves: `(dataset, "noshift", "c-target-halves", r)`.
   - E6, keeping a point: `(dataset, "e6-keep", r_shift, r)`.
   - E6, halving the kept target: `(dataset, "e6-r<r_shift>", "c-target-halves", r)`.
   - APS random draws: `(dataset, "u")`.
   - PC-ST random draws: `(dataset, "noshift", "c1-pc", r, α)` in E5 and E9, so E9 at T = 1 equals E5 exactly; `(dataset, "e6-r<r_shift>", "c1-pc", r, α)` in E6.
   - Online Shoppers in E6 keeps E4's seeds, so E4's methods reproduce E4 exactly.
3. **MMLU categories.** These are the labels stored in G8's files: STEM; humanities; social sciences; and other (business, health, misc.). Probabilities are the softmax over the four answer-letter logits.
4. **E9.**
   - The temperatures are exactly the registered values: 0.5, 0.71, 1, 1.41 and 2.
   - Tabular models use their log-probabilities as logits.
   - A setting whose coverage is the same at every T gets Spearman ρ = 0.
5. **LS-CP.** A class absent from the calibration half keeps a ratio of 1 in the EM steps, an estimate of 0 and a weight of 1.
6. **E8 (fixed before C3 ran).**
   - Settings: the 22 damaged E4 settings, with E4's splits and seeds. At m = all, every method is computed exactly as in C2.
   - Subsamples: the first m points of one random order of the adaptation half, seeded by `(dataset, target, "e8-sub", r)`. A level with m at least the adaptation-half size is not run, because it equals "all" (HAR: m = 2,000).
   - PC-ST keeps E4's random-number seed at every m: its source tuning is the same, and its random labels are the first m draws.
   - Methods: those whose sets depend on the adaptation half. These are QTC, ECP-1, ECP-2, PC-hard, PC-ST, WCP, SFCP, LS-CP, the oracle (calibrated on the m labelled points) and, from C4, Conf-OT. E8-H1 covers all of them; E8-H2 covers the label-free ones (all but the oracle). Split CP and Mondrian split CP do not use the adaptation half.
   - n\*_L uses each method's MAE at m = all. "More than available" counts as larger than any number in the median.
   - The training-seed sensitivity uses HAR and Online Shoppers with the same three models, at seeds 1 and 2.
7. **E12 (fixed before C3 ran).**
   - Class means are s_K z_k, with z_k \~ N(0, I) drawn once per K from `("e12-means", K)`. s_K is 0.644, 0.876 and 1.45 for K = 2, 10 and 100, so that the source Bayes classifier is 80% accurate. Source class shares are uniform.
   - Each replication draws 2,000 points for each of the source calibration and fitting halves (E4's design uses the fitting half for PC-ST and WCP), and 2,000 for each of the target adaptation and evaluation halves.
   - Seeds: source `("e12-source", K, rep)`, target `("e12-target", K, shift, rep)`, PC-ST `("e12-pc", K, classifier, shift, rep)`. Both classifiers see the same data.
   - Covariate shift: q(x, y) ∝ p(x, y) exp(βᵀx), with |β| = 1 along a fixed random direction `("e12-tilt")`. So y \~ q(y) ∝ exp(βᵀμ_y) and x | y \~ N(μ_y + β, I), and p(y|x) is unchanged. The true ratio is exp(βᵀx) / E_p[exp(βᵀx)].
   - Label shift: target shares q \~ Dirichlet(1), redrawn in every replication. LS-CP's true weights are q_k K, clipped as in LS-CP.
   - Concept twins: the same target points, labelled y (twin A, the source's p(y|x)) and (y + 1) mod K (twin B). Every method is run separately on each twin, so the check that the label-free methods give the same sets compares two independent runs.
   - Confidence only: target data from the source distribution, with the target predictions at temperature 0.5 (0.25 overall for the overconfident classifier).
   - α = 0.1 and LAC, with the margin score for PC; WCP uses x as its features. Section 8's other levels and scores apply to the groups with 100 trials, so not to E12.
8. **E7 (fixed before C4a ran).**
   - E7 runs in parts, one ImageNet-C category each: C4a noise, C4b blur, then weather and digital in C5. C5 joins them, runs E7's tests over all 60 series, and judges damage with the Holm family of all 300 settings. Each part reports its own series only, as provisional statistics without p-values.
   - Trial design: in trial r the 50,000 images are split at random into two halves, seeded by `("imagenet-c", "c-image-split", r)` and the same for every model, distortion and severity. The source takes the clean copies of one half (calibration and fitting halves, 12,500 each), and the target the distorted copies of the other half (adaptation and evaluation halves, 12,500 each). So no image calibrates its own distorted copy, and each dose–response series is paired.
   - Seeds: APS draws `("imagenet-c", "u")` for the clean set and `("imagenet-c", "u", target)` for each distorted set; PC-ST `("imagenet-c", target, "c4-pc", r, α)`.
   - Scores: LAC for every method; APS for split CP and the oracle (E7-H1); the margin score for split CP, the oracle, PC-hard and PC-ST. R is the set-size ratio to the oracle with the same score (margin for PC-ST). The shortfall is (1−α) − C̄.
   - A series whose value is the same at every severity gets ρ = 0, as in E9. With 60 series, the sign-flip tests use 100,000 random sign patterns.
   - Damage: E3's test, with all 50,000 clean images as calibration set and all 50,000 distorted images as target, as the registered test specifies.
   - E7 dose: the drop in accuracy is the clean set's top-1 accuracy minus the distorted set's, per setting.
   - Runs (fixed before C5b ran, 11 Dec 2026): weather is C5a and digital is C5b. C5b also joins the four parts and runs E7's tests, reading the earlier parts' saved results (summary, settings, checks, failures, configuration), which are embedded in the C5b notebook. Each of these files is checked against the SHA-256 of the copy verified when its part ran, so the join uses exactly those results.
9. **Conf-OT and its reproduction gate (fixed before C4c ran, 10 Dec 2026).**
   - Source: no public code was found (paper, NeurIPS page, GitHub), so Conf-OT is our implementation of arXiv:2507.10425 v2 (`conf_ot.py`), as section 5 allows.
   - The variant used in confirmatory tests: free-form weights, the weighted-CDF bound (7), the (f, U) auxiliary distributions and LAC. This is the paper's main setting for images. The (min, max) construction is exploratory only.
   - Taken from the paper: weights start from U(0, 1) in log space and are normalized by a softmax. The bound (7) is estimated by (26) on K equally spaced points of [0, 1], with the KDE and the calibration CDF weighted by w and the density differentiated (section 4, Remark A.1). The KDE is reflected at 0 and 1, with Scott's bandwidth × 0.1. Adam uses learning rate 0.001 and β = (0.9, 0.999), on all weights in every step, for 1,000, 3,000 or 5,000 steps at severity 1, 3 or 5. The test point gets unnormalized weight 1, so w_i = w̃_i / (1 + Σ w̃_j).
   - Open details, fixed here: K = 1,000. The bandwidth is 0.1 × SD (ddof 1) × n^(−1/5) of the n calibration scores, computed once; the KDE's mixture weights are the current w in every step. The (f, U) labels are drawn once per optimization, because the paper sorts the auxiliary scores "only once during optimization". Adam's ε is 10⁻⁸ (PyTorch's default). The derivative of |·| at 0 is 0. Severities 2 and 4 use 2,000 and 4,000 steps, and every other dataset 1,000.
   - Gate protocol (section 10): the 45 configurations our predictions can match are Table 6's rows without label shift, for torchvision's ResNet-50 on the 15 distortions at severities 1, 3 and 5. The rows with label shift are not matched, because the paper does not give its resampling procedure in full. iWildCam is not matched, because the paper trains its own ResNet-50. The paper's sizes are used: 300 clean calibration images, 300 unlabelled distorted images and 30,000 distorted test images, with no image shared between them. Trial r's image order is seeded by `("imagenet-c", "c4c-split", r)` and is the same for every setting. There are 100 trials (the paper used 10). The gate passes if our mean coverage is within 0.02 of the paper's in all 45 configurations. The Table 6 values in the code were checked against the PDF.
   - Exploratory, no decision: uncorrected split CP, the oracle and (min, max) against Table 6, and Conf-OT's gain over uncorrected against the paper's gain. Three other readings of open details run in trials 0–9, with the same draws as the main variant: the weighted Scott bandwidth recomputed and differentiated in every step; the labels redrawn in every step; and the density not differentiated, for both (f, U) and (min, max). The last was added because, on synthetic 1,000-class data, (min, max) coverage depended on it.
   - If the gate fails, Conf-OT is reported as not reproduced and enters no confirmatory test, so E4b's Holm family is its other 7 tests.
10. **Group B, ALine-CP, N2 and N3 (fixed before C5c ran, 13 Dec 2026).**
    - Models. The pool P (17, ImageNet-1k only): R2's ResNet-50, ViT-B/16 and ConvNeXt-T, and G7's AlexNet, ShuffleNetV2, ResNet-18, VGG-16-BN, MobileNetV3-L, DenseNet-121, ViT-B/32, Inception-v3, EfficientNet-B0, ResNet-50 (modern recipe), Swin-T, MaxViT-T, ConvNeXt-B and EfficientNetV2-S. Extra data (5): G7's RegNetY-16GF and ViT-B/16 (SWAG pretraining), CLIP RN50 and ViT-B/32, and R2's CLIP ViT-B/16.
    - Trials: E4's splits, APS draws and PC-ST seeds `(dataset, target, "e4-pc", r, α)`, for r = 0–24. So R2's four models reproduce C2's group-A trials 0–24 at α = 0.1. C5c first checks that all 22 models' files hold the same image ids and labels.
    - Methods and scores are those of group C: LAC for every method; APS for split CP and the oracle; the margin score for split CP, the oracle and PC. ALine-CP runs with LAC and APS. Damage: E3's test with the whole holdout as calibration set, Holm over the 88 settings.
    - ALine-CP: the pairs are the 272 ordered pairs of distinct pool models. A model's top-1 label is its largest probability (the first on ties). c_S is clipped to [10⁻⁴, 1 − 10⁻⁴] like the agreement shares. If all 272 clipped probit(g_S) values are equal at some t (only at the ends of the grid), that line is a_t = 1, b_t = mean probit(g_T) − mean probit(g_S). LAC sets {y : p ≥ t} are evaluated exactly.
    - ALine-CP with APS: step 5 is written for LAC, whose sets shrink as t grows. APS sets grow with t, so the same rule (the smallest sets predicted to reach 1 − α, otherwise the largest sets) picks the smallest qualifying t, and t = 1 if none qualifies. APS enters no N3 test.
    - N2: C̄_T is split CP's (LAC) mean coverage. acc_ID is top-1 accuracy on the whole source holdout (ImageNet val, or its 10,000 images of the 200 classes for R and A). Both are clipped to [10⁻⁴, 1 − 10⁻⁴] before the probit. S̄_ID is the mean over trials of split CP's mean APS set size on the fitting half. R² = 1 − SS_res/SS_tot.
    - N2-H1 and N2-H2 hold only if R² ≥ 0.80 on all three of V2, Sketch and R. "Above the line" (N2-H3) is a positive residual from the line of the 17 pool models on the same shift (for ImageNet-A, the A line).
    - N2's bootstrap: 10,000 resamples of the 17 models with replacement, seeded by `("n2-boot", line, shift)`, with percentile intervals. Resamples with no spread are skipped and counted. The coverage line reported beside ALine-CP's agreement line at each t is probit(c_T) on probit(c_S) across the pool, with c_T from the evaluation half. N2's description of the LLMs and tabular models uses C2's saved results, in C5d.
    - N3: both tests use the damaged settings of the 17 pool models, and the six-setting rule applies to that number. McNemar's p is the one-sided binomial tail over the settings where exactly one method is efficiently restored (p = 1 if there are none). The sign-flip test uses 100,000 random sign patterns. "Over-covers" means C̄ > 1 − α + 0.02. The dataset-level sensitivity averages the N3-H1 differences per shift and applies an exact sign test over the shifts.
11. **E11's signals (fixed before C5c ran, 13 Dec 2026).** C5c computes them for group B; C5d uses the same code (`e11_signals.py`) for the other groups.
    - Each signal compares the source fitting half with the adaptation half in every trial, and a setting's value is the mean over its trials. Split CP's thresholds come from the calibration half.
    - S1 = mean top-1 probability on the fitting half − on the adaptation half. S2 = mean entropy on the adaptation half − on the fitting half. S4 = (mean LAC set size on the adaptation half − on the fitting half) / on the fitting half; S5 is the same for APS.
    - S3: WCP's domain classifier (standardized features, logistic regression with C = 1), by stratified 5-fold cross-validation over the fitting half (0) and the adaptation half (1). Folds are shuffled with seed `(dataset, target, "e11-folds", r)`, and one AUC comes from the pooled out-of-fold probabilities. N1-P2's "mean AUC" is S3.
    - S6: the mean, over the other models of the group with the same source and target, of the share of adaptation-half points where the two top-1 labels differ minus the same share on the fitting half. Group A+ has one model per dataset, so its CatBoost settings use group A's three models on the same data.
    - AUROC: larger values count as warning of failure (S4 and S5 enter signed), and ties count one half.
12. **E10, E11, N1 and N5 (fixed before C5d ran, 16 Dec 2026).**
    - Sources. C5d computes the signals and N1's per-trial quantities for groups A, A+, C, D, E, F, G and the training seeds from the prediction files. It uses the trial splits and APS draws of the run that measured each setting (C2, C4a–C5b, C1's E5). Group B's come from C5c. WCP's features are the raw inputs for tabular data and prediction features otherwise, as in those runs. Built-in check: C5d's ECP f(u) must equal the saved summaries' in every setting and α.
    - The earlier runs' saved summaries, settings, tests and checks are read from an input dataset of those 20 files, because Kaggle limits a notebook's source to 1 MB. Each is checked against the SHA-256 of the copy verified when its run ran.
    - "Label-free methods" (E10-H1, N5) means E4b-H3's list without Conf-OT: QTC, ECP-1, ECP-2, PC-hard, PC-ST (margin score), WCP and SFCP (LAC). ALine-CP ran only on group B, so it cannot enter. LS-CP and Mondrian split CP are the label-shift references.
    - E10: a damaged setting of A, A+, D or E qualifies if split CP's mean number of eligible classes over trials (LAC, α = 0.1) is at least 5. FUC comes from C2's saved summaries. CivilComments' settings are undamaged, so its groups do not enter. E10-H1 is judged over the methods restored in at least one qualifying setting. E10-H2 uses d = FUC(split CP) − FUC(Mondrian) per setting, one-sided sign-flip (exact up to 22 settings, else 100,000 patterns).
    - E11: the units are the 448 settings of A, A+, B, C, D, E and F. A's 16 ImageNet settings are also B settings; both count, and they share bootstrap clusters. AUROC = P(a failing setting's signal > a non-failing one's) + ½ P(equal). A cluster is dataset × model; group F's four settings per model form one cluster, because they share the MMLU questions.
    - E11's bootstrap: 10,000 resamples of clusters, seed `("e11-boot")`, percentile intervals. Resamples with no failure or no non-failure are skipped. E11-H3's p = (1 + #{Δ_b ≤ 0}) / (1 + valid resamples), on the units with both signals; it is supported if p < 0.05 and Δ > 0.
    - N1-P1: the units are the damaged settings of A, A+, B, C, D, E and F at α = 0.1, with τ = 1 − the LAC threshold. "The median trial has f(u) ≥ τ_S/τ_O" means f(u)·τ_O ≥ τ_S in at least half of the trials. ECP-1 and ECP-2 are judged separately, and the prediction holds if both reach 90%.
    - N1-P2: the units are the 496 settings of groups A to G. The "mean AUC" is S3, and |C̄(WCP) − C̄(split CP)| uses LAC at α = 0.1 from the saved summaries.
    - N5's data: the damaged settings of A, A+, B, C, D, E and F (α = 0.1, primary scores). Inputs: the number of classes; modality (tabular: A's and A+'s tabular data; image: A's ImageNet settings, B, C and D; text: E and F); ECP-1's mean f(u); and S1–S6. The folds are A, A+, B, C, D, E and F, and N5-P sums over the held-out groups. The guide fitted on all groups is reported.
    - N5's tree: the depth-≤2 tree with the most efficiently restored training settings, by exhaustive search. Each leaf picks its best method (ties: the order above), with at least 10 settings per leaf. Thresholds sit midway between distinct values; modality splits one category from the rest; a missing value goes right. A split is kept only if it strictly raises the count; ties go to fewer leaves, then feature order, then the lower threshold.
    - Sensitivity: one correction over the 23 tests that ran (Conf-OT's E4b-H1 did not); a test holds if it held in its family and its all-test Holm p is below 0.05. E4b leaves out each of A+, D, E and F, with C2's code; E11 leaves out each of the seven groups. Training seeds: E10 and E11 with the seed-1 and seed-2 tabular settings in place of seed 0's. Dataset level: E10-H2 averaged over models per dataset × target, with an exact sign test.
    - Secondary (groups with 100 trials: A, A+, D, E and F, plus G for N1-P2): α = 0.05 and 0.2, and APS and RAPS where the methods have them. E10-H1 and N5 with APS or RAPS use QTC, WCP and SFCP. Damage stays as judged at α = 0.1 with LAC.
13. **N1 identities.**
    - N1-1 (PC-hard) applies to finite thresholds. A trial whose adaptation half is too small for a finite threshold is counted separately.
    - N1-3 (ECP) is checked with a tolerance of 10⁻¹², because E4's formula rounds in the last digit.
14. **Runs.**
    - C1 also carries the training-seed sensitivity (section 8) for its tabular settings.
    - Conf-OT's E5 and E9 numbers come from the run that passes its gate (section 10).
    - Settings run in parallel processes; the results do not depend on their order.
    - C2 runs as two parts to fit the time limit, as the registered text allows: C2a (group A and the training seeds; E4b-H1) and C2b (groups A+, D, E and F; E4b-H2 to H5). The parts' saved summaries are joined into the C2 report, which is identical to a single run.
    - Each setting runs with one BLAS thread per process. E4 ran with four threads in one process. For WCP on HAR and ISOLET (logistic regression on 561 and 617 input features) this moves the domain classifier's fit within the solver's tolerance (setting means within 0.0005 in coverage); every other method and setting reproduces E4 exactly.
    - Found in C3, by comparing E8 at m = all with C2a: results are bit-identical within a run, but across Kaggle sessions two computations can differ in the last digit, because NumPy's exp and log take different code paths on different CPUs. These are WCP's domain classifier and the margin score on ImageNet, whose half-precision logits put many scores exactly at the threshold. Setting means move by at most 0.00075 in coverage and 0.9% in set size. Every comparison in a registered analysis is made within one run.
    - Found in C3: N1-1 (PC-hard ≤ top-1 accuracy) assumes no exact ties. A PC-hard threshold of exactly 0 (30 of E8's 68,700, all at m = 50 and α = 0.05 on ImageNet) admits every tied top class, and 25 of these exceeded accuracy. N1-1 holds for every negative threshold.
    - C3 runs E8 and E12 together in one notebook, of about 4 hours.
    - C5 runs as four notebooks: C5a and C5b (E7), C5c (group B: N2, N3, and group B's E11 signals, about 3 hours) and C5d (E10, E11, N1's predictions, N5, N2's description of the LLMs and tabular models, and the closing sensitivity and secondary analyses; about 2.5 hours).

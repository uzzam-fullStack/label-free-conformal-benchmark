# label-free-conformal-benchmark

**When does label-free conformal recalibration work? A cross-modality stress test under distribution shift.**

Conformal prediction promises that its prediction sets contain the true label with a chosen probability
(for example 90%), but only when test data look like calibration data. Several recent methods try to
restore this guarantee under distribution shift using **unlabelled** target data. This repository
compares them head-to-head, on tabular data and images, under one protocol: the same models, data
splits, random seeds and statistical tests for every method.

## Status

| Experiment | Question | Status | Result so far |
|---|---|---|---|
| E0 | Train models and cache their predictions | Tabular and ImageNet family done; prediction files archived with a SHA-256 manifest | 3 tabular datasets x 3 models; 5 ImageNet sets x 4 models |
| E1 | Without shift, does coverage match exact finite-sample theory? | Done, plus a fresh-split re-check (E1b) | 189 of 189 settings pass; 540 of 540 with five fresh seeds |
| E2 | Do our implementations reproduce the published numbers? | QTC and ECP done; OT pending | 22 of 22 gates pass (largest coverage gap 0.008) |
| E3 | How much does shift damage standard conformal prediction? | Tabular and images done | Coverage lost in 33 of 81 tabular and 140 of 144 image settings |
| E4 | Head-to-head comparison of label-free fixes | Done (pre-registered) | Every method raises mean coverage; none restores it both reliably and efficiently |
| E5-E12 | Harm without shift, label shift, dose-response, sample size, overconfidence, worst-class coverage, warning signals, synthetic mechanisms | Planned | |
| E13-E14 | BREEDS; EACP and Conf-OT (stretch) | Planned | |

### Results so far
- **The pipeline is exact.** Without shift, mean coverage over 100 random splits matches the exact
  beta-binomial theory in all 189 settings, and the image models reproduce their published ImageNet
  top-1 accuracy to within 0.04 points.
- **Shift damage ranges from none to total.** At a 90% target, uncorrected coverage is unchanged on
  ISOLET, falls to 0.82-0.86 on Online Shoppers, to 0.37-0.39 on ImageNet-Sketch (LAC) and to
  0.00-0.09 on ImageNet-A (LAC, standard models).
- **Score and model matter as much as the shift.** APS keeps far more coverage than LAC, and zero-shot
  CLIP loses the least; APS prediction sets grow under shift while LAC sets do not, so LAC fails silently.
- **Published methods reproduce exactly.** Our QTC and ECP match all 22 published ResNet-50 values.
- **The one borderline E1 result was chance.** On ImageNet-A, APS and RAPS sat slightly below theory for all
  four models with the original splits; with five fresh sets of splits every setting passes (E1b).
- **Every label-free method helps on average; none is both reliable and efficient (E4, pre-registered).**
  All five tested methods raise mean coverage over the 22 damaged settings (Holm p < 0.001). Source-tuned
  pseudo-calibration restores 19 of them, but by over-covering with large sets (100-130 labels on ImageNet-V2,
  where 3-7 suffice); QTC restores 11, and its error follows the change in the model's calibration
  (Spearman 0.52, p = 0.004). ECP never acts on the tabular data, and no method repairs Online Shoppers.

## Repository layout

```
README.md, *.py, *.ipynb   code: experiment scripts, label-free methods, tests, notebooks
preregistration/           pre-registered plans (Markdown, and the PDF registered on OSF)
runs/                      executed notebooks, exactly as run (with their printed output)
results/                   results of every run: summaries, per-split tables, figures
    e1/  e3/               tabular experiments
    e1_images/  e3_images/ image experiments (run R2)
    e2/                    reproduction gates
    e1_fresh/              E1 repeated with fresh splits (E1b)
    e4/                    head-to-head comparison (E4)
    predictions/           manifest of the archived prediction files of runs R1 and R2
    run_logs/              full log of each run
```

## Code

| File | Purpose |
|---|---|
| `cpshift.py` | Conformal core shared by all experiments: LAC, APS and RAPS scores, quantiles, exact coverage theory, exact shift test, Holm correction, random-split trials, cache I/O |
| `methods.py` | Label-free recalibration: QTC (-T, -S), ECP (1, 2), pseudo-calibration (hard, source-tuned), weighted conformal prediction with oracle or domain-classifier weights |
| `data_tabular.py` | Download and source/target splits for ISOLET, HAR and Online Shoppers |
| `data_images.py` | ImageNet-family data: locating ImageNet val, streaming tar extraction, reading the Sketch zip in place, labels |
| `build_tabular_cache.py` | Run R1: XGBoost, LightGBM and an MLP per tabular dataset; cached probabilities |
| `build_image_cache.py` | Run R2: ResNet-50, ViT-B/16, ConvNeXt-T and zero-shot CLIP ViT-B/16 on ImageNet val, -V2, -Sketch, -R, -A; cached logits |
| `e1_sanity.py` | E1: no-shift sanity check |
| `e2_reproduction.py` | E2: reproduction gates against the QTC and ECP papers |
| `e3_shift_damage.py` | E3: coverage damage under shift |
| `e1_fresh_splits.py` | E1b: E1 repeated with fresh random splits; group and pooled tests |
| `fetch_predictions.py` | Collects the prediction files of runs R1 and R2 from earlier notebook versions, identified by reproducing the verified accuracies; SHA-256 manifest |
| `e4_label_free.py` | E4: pre-registered head-to-head comparison; hypotheses H1-H4, sensitivity and secondary analyses |
| `make_notebooks.py` | Builds the notebooks from the tested source files |
| `test_*.py` | Unit and end-to-end tests: brute-force reference implementations, simulations with known answers, fake files in the real data formats |

## Running the experiments

Each experiment has a notebook that writes the code to disk, runs the tests, runs the experiment and
packs its results into `<experiment>_results.zip`. They were run on Kaggle in this order:

| Notebook | Hardware | Input | Runtime |
|---|---|---|---|
| `e1_sanity_check.ipynb` (run R1 + E1, tabular) | CPU, internet | none | about 5 min |
| `e3_shift_damage.ipynb` (E3, tabular) | CPU | output of R1 | about 1 min |
| `r2_image_models.ipynb` (run R2 + E1/E3, images) | GPU (2x T4), internet | ImageNet Object Localization Challenge data | about 1 hour |
| `e2_reproduction.ipynb` (E2) | CPU | output of R2 | about 5 min |
| `predictions_r1_r2.ipynb` (archive of the R1 and R2 predictions) | CPU, internet, Kaggle API token | earlier versions of the R1/R2 notebook | about 5 min |
| `e1_fresh_splits.ipynb` (E1b) | CPU | predictions of R1 and R2 | about 40 min |
| `e4_label_free.ipynb` (E4) | CPU | predictions of R1 and R2 | about 2 hours |

The same steps from a shell:

```bash
pip install numpy scipy pandas scikit-learn xgboost lightgbm matplotlib
python test_cpshift.py && python test_methods.py && python test_e3.py && python test_e1_fresh.py && python test_fetch_predictions.py && python test_e4.py

# tabular (run R1, E1, E3)
python build_tabular_cache.py --raw-dir data/raw --cache-dir caches
python e1_sanity.py --cache-dir caches --out-dir results/e1
python e3_shift_damage.py --cache-dir caches --out-dir results/e3 --e1-summary results/e1/e1_summary.csv

# images (run R2, E1, E3, E2; GPU)
pip install torch torchvision open_clip_torch
python build_image_cache.py --out-dir . --imagenet-root /path/to/imagenet-object-localization-challenge
python e1_sanity.py --cache-dir caches --out-dir results/e1_images
python e3_shift_damage.py --cache-dir caches --out-dir results/e3_images --e1-summary results/e1_images/e1_summary.csv
python e2_reproduction.py --raw-dir raw_logits --out-dir results/e2 --e3-summary results/e3_images/e3_summary.csv

# E1b and E4 (prediction files of runs R1 and R2 in r1/ and r2/)
python e1_fresh_splits.py --cache-dir r2/caches --out-dir results/e1_fresh --pattern 'imagenet*__*.npz' \
    --seed0-summary r2/results/e1_images/e1_summary.csv
python e4_label_free.py --cache-dir r1/caches r2/caches --features-dir r1/caches --out-dir results/e4
```

## Data

No data are stored in this repository; the code downloads every dataset from its original source and
records a SHA-256 checksum of each archive. None of the datasets was collected by a government body.

| Dataset | Classes | Source (calibration) | Shifted target |
|---|---|---|---|
| [ISOLET](https://archive.ics.uci.edu/dataset/54/isolet) | 26 spoken letters | isolet1-4 (120 speakers) | isolet5 (30 new speakers) |
| [HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | 6 activities | 21 subjects | 9 new subjects |
| [Online Shoppers](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) | purchase yes/no | sessions Feb-Oct | sessions Nov + Dec |
| ImageNet validation set | 1,000 | 50,000 images | - |
| [ImageNet-V2](https://huggingface.co/datasets/vaishaal/ImageNetV2) (matched frequency) | 1,000 | - | 10,000 re-collected photos |
| [ImageNet-Sketch](https://huggingface.co/datasets/songweig/imagenet_sketch) | 1,000 | - | 50,889 sketches |
| [ImageNet-R](https://github.com/hendrycks/imagenet-r) | 200 | - | 30,000 renditions |
| [ImageNet-A](https://github.com/hendrycks/natural-adv-examples) | 200 | - | 7,500 natural adversarial photos |

The tabular datasets are from the UCI Machine Learning Repository (CC BY 4.0). ImageNet is used under
its terms for non-commercial research; no images are stored or redistributed, only model predictions.

## Methods compared

| Method | Reference |
|---|---|
| Split conformal prediction (LAC, APS, RAPS scores) | Sadinle et al. 2019; Romano et al. 2020; Angelopoulos et al. 2021 |
| QTC, QTC-T, QTC-S | [Yilmaz & Heckel, arXiv:2210.04166](https://arxiv.org/abs/2210.04166) |
| ECP 1, ECP 2 | [Kasa et al., arXiv:2406.01416](https://arxiv.org/abs/2406.01416) |
| Pseudo-calibration (hard, source-tuned) | [Siahkali, Verma & Gupta, arXiv:2602.14913](https://arxiv.org/abs/2602.14913) |
| Weighted conformal prediction | Tibshirani, Barber, Candes & Ramdas, NeurIPS 2019 |
| Optimal-transport weighting (planned) | Correia & Louizos |

## Pre-registration

E4 was pre-registered before it was run: [`preregistration/PREREGISTRATION_E4.md`](preregistration/PREREGISTRATION_E4.md),
and the identical PDF on OSF Registries ([osf.io/672jr](https://osf.io/672jr), 12 November 2026, embargoed; PDF SHA-256
`9c3fdada1b8f31394000e9a27dd5b1b52f0812109cbaa8940317d26a316c6eee`). Two of its four predictions (H2, H4) did not
hold, and the results report them as such.

## Pre-specified design
- **Splits.** Source data: 30% holdout as the calibration pool (never used for fitting or tuning), 15%
  of the rest for early stopping, the rest for training; stratified by class; seed 0. HAR windows
  overlap by 50%, so HAR is split in contiguous blocks with boundary windows removed.
- **Conformal settings.** Scores LAC, APS (randomized) and RAPS (randomized, lambda = 0.01, k_reg = 1);
  alpha 0.1, 0.05 and 0.2; 100 random 50/50 calibration splits of the holdout, shared by all
  experiments, models and scores of a dataset (paired design).
- **E1.** Coverage over random splits follows an exact beta-binomial law; z-test of the mean
  (Bonferroni over all settings) and a Monte Carlo band for the spread.
- **E2.** ResNet-50, 90% target, 25,000-image calibration halves of ImageNet val, the whole shifted set
  as unlabelled target; pass = within 0.02 coverage and 15% set size of the published value. For
  ImageNet-R and -A, each paper's label protocol is identified by matching its uncorrected coverage.
- **E3.** Calibration on the whole holdout; exact beta-binomial test of target coverage, Holm-corrected
  (5% family-wise). The coverage gap is split exactly into a class-mix part and a within-class part.
- **E4.** Pre-registered (above): 25 model-shift settings and 100 paired trials. Each trial splits the source
  holdout into a calibration half and a fitting half, and the target into an adaptation half (unlabelled, given
  to the methods) and an evaluation half (labelled, used only to measure). A labelled-target oracle is the
  reference; H1 and H3 are tested with Holm correction.

## Citation
Paper in preparation.

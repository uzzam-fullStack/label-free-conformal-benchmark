# label-free-conformal-benchmark

Code and results for the paper **"Can conformal prediction be repaired without labels? A pre-registered test
across data types"** by Muhammad Uzzam.

Conformal prediction gives a set of possible classes that contains the true one at a promised rate, such as 90%.
The promise can fail when new data differ from the data used to set it up. Several methods try to restore it from
unlabelled new data alone. This repository compares eight of them on images, text and tabular data, in 432 settings
(one model on one change in the data), with the predictions registered in advance.

## Main results

- Without repair, coverage was damaged in 404 of the 432 settings.
- Five of the eight methods raised coverage on average, but none could be relied on. No method restored the rate with
  sets of reasonable size in more than 12 of the 21 damaged settings outside ImageNet, or in more than about a
  quarter of the 383 on ImageNet.
- Changing only the model's confidence moved the coverage of one leading method (QTC) from 78% to 100%.
- In the 22 image and tabular settings where it was tried, setting the threshold on 100 labelled new examples always
  gave a good repair on average.

## Check the paper's numbers

The saved results are enough. No model has to be run and no dataset has to be downloaded.

```bash
pip install numpy scipy pandas matplotlib
python paper/paper_tables.py               # every numbered result table that comes from the saved results
python paper/paper_figures.py --out figures   # Figures 1 to 3
```

`paper_tables.py` prints Tables 3 to 5 and S5 to S11, S16 and S17. Tables S2, S3 and S12 come from the
`*_hypotheses.csv`, `*_tests.csv` and `*_counts.csv` files of the runs and from `results/c4c/`. Table S4 comes from
the summaries of runs C2a and C2b.

## Repository layout

```
README.md, *.py, *.ipynb   code: experiment scripts, methods, tests, notebooks
paper/                     scripts that rebuild the paper's tables and figures from results/
preregistration/           the two registered plans, and the list of departures from them
runs/                      executed notebooks, exactly as run (with their printed output and the code they used)
results/                   results of every run: summaries, per-trial tables, figures
```

The 14 largest per-trial files, `results/c1/c1_trials_*.csv.gz`, `results/c3/c3_e8_trials_*.csv.gz` and
`results/c3/c3_e12_replications.csv.gz` (98 MB together), are not in this repository because of their size. They are in
the full archive on Zenodo, which also holds everything that is here. The scripts in `paper/` do not need them.

## Runs and results

| Run | Question | Results |
|---|---|---|
| E1, E1b | Without a change in the data, does coverage match the exact theory? | `results/e1/`, `e1_images/`, `e1_fresh/` |
| E2 | Do QTC and ECP reproduce their published numbers? | `results/e2/` (22 of 22 checks pass) |
| E3 | How much does a change in the data damage conformal prediction? | `results/e3/`, `e3_images/` |
| E4 | First registered comparison, 25 settings | `results/e4/` |
| G1 to G4 | Predictions on ImageNet-C (15 kinds of degradation, 5 strengths, 4 models) | `results/imagenet_c_*/` |
| G5, G6, G6b | Predictions on iWildCam, RxRx1, Amazon and CivilComments | `results/wilds/`, `wilds_text/`, `wilds_text_civil/` |
| G7 | Predictions of 18 more ImageNet models | `results/image_models/` |
| G8 | Predictions of four open language models on MMLU | `results/llm_mmlu/` |
| R1b | CatBoost, and three training seeds for the tabular models | `results/tabular_seeds/` |
| C1 | No change in the data (E5), a change in the class shares only (E6), a change in confidence only (E9) | `results/c1/` |
| C2a, C2b | The methods on the first-round settings, and on new data (E4b) | `results/c2a/`, `c2b/` |
| C3 | Sample size and labelled examples (E8), simulated data (E12) | `results/c3/` |
| C4a, C4b, C5a, C5b | Strength of the degradation on ImageNet-C (E7), in four parts and joined | `results/c4a/`, `c4b/`, `c5a/`, `c5b/`, `e7/` |
| C4c | Does our Conf-OT reproduce its published numbers? It does not (9 of 45) | `results/c4c/` |
| C5c | 22 ImageNet models, and our method based on agreement between models (N2, N3) | `results/c5c/` |
| C5d | Warning signals (E11), classes (E10), ECP's limit (N1), a rule for choosing a method (N5) | `results/c5d/` |

The prediction files themselves are not stored here, because of their size (about 45 GB). Each run lists them with
their SHA-256 in a manifest, and the scripts below create them again.

## Code

| File | Purpose |
|---|---|
| `cpshift.py` | Conformal core shared by all experiments: LAC, APS and RAPS scores, quantiles, exact coverage theory, exact shift test, Holm correction, random-split trials, cache I/O |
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
| `build_wilds.py` | Run G5: official WILDS archives (SHA-256 checked) and official WILDS checkpoints; reproduces the official metrics and predictions |
| `build_wilds_text.py` | Runs G6 and G6b: official WILDS text archives (SHA-256 checked), the pinned DistilBERT tokenizer (git blob SHA-1 checked) and the official WILDS checkpoints; reproduces the official metrics, predictions and evaluation data; stores no text |
| `build_imagenet_c.py` | Runs G1-G4: ImageNet-C predictions, read from the official archive while it downloads (MD5 and size checked), plus a clean control through the same pipeline and a protocol check (precision, JPEG decoder, resizing) |
| `build_image_models.py` | Run G7: 18 more ImageNet models on R2's five sets; same images as R2 (ids, labels and a control model checked), pinned archives and weights (SHA-256), published accuracies reproduced |
| `build_llm_mmlu.py` | Run G8: MMLU and four open LLMs, each pinned to one Hugging Face revision and checked file by file; the original 5-shot prompt; logits of the answer letters A-D for every question |
| `build_tabular_seeds.py` | Run R1b: CatBoost and training seeds 0, 1, 2 for every tabular model, on R1's data and splits (checked element by element), with R1's models retrained as a control |
| `methods.py`, `methods_c.py` | The label-free methods: QTC, ECP, pseudo-calibration, WCP; and SFCP, LS-CP, one threshold per class |
| `conf_ot.py` | Conf-OT, written from its paper |
| `aline.py` | Our method based on agreement between models |
| `c_data.py`, `c_manifests.py` | Find the prediction files of the earlier runs, check each against its registered SHA-256, and load them |
| `c1_analyses.py` to `c5d_analyses.py` | Runs C1 to C5d of the second registered plan |
| `e7_combine.py` | Joins the four parts of E7 and runs its registered tests |
| `e11_signals.py`, `c5d_signals.py` | The six warning signals |
| `paper/paper_tables.py`, `paper/paper_figures.py` | Tables and figures of the paper |
| `make_notebooks.py` | Builds the notebooks of runs R1 to G8 and R1b from the tested source files |
| `test_*.py` | Unit and end-to-end tests: brute-force reference implementations, simulations with known answers, fake files in the real data formats |

## Running the experiments

Each experiment has a notebook that writes the code to disk, runs the tests, runs the experiment and
packs its results into `<experiment>_results.zip`. They were run in this order:

| Notebook | Hardware | Input | Runtime |
|---|---|---|---|
| `e1_sanity_check.ipynb` (run R1 + E1, tabular) | CPU, internet | none | about 5 min |
| `e3_shift_damage.ipynb` (E3, tabular) | CPU | output of R1 | about 1 min |
| `r2_image_models.ipynb` (run R2 + E1/E3, images) | GPU (2x T4), internet | ImageNet Object Localization Challenge data | about 1 hour |
| `e2_reproduction.ipynb` (E2) | CPU | output of R2 | about 5 min |
| `predictions_r1_r2.ipynb` (archive of the R1 and R2 predictions) | CPU, internet, Kaggle API token | earlier versions of the R1/R2 notebook | about 5 min |
| `e1_fresh_splits.ipynb` (E1b) | CPU | predictions of R1 and R2 | about 40 min |
| `e4_label_free.ipynb` (E4) | CPU | predictions of R1 and R2 | about 2 hours |
| `g1_imagenet_c_noise.ipynb` (G1) | GPU (2x T4), internet | ImageNet Object Localization Challenge data | about 1.5-2 hours |
| `g2_imagenet_c_blur.ipynb` (G2) | GPU (2x T4), internet | ImageNet Object Localization Challenge data | about 2 hours |
| `g3_imagenet_c_weather.ipynb` (G3, plus the protocol check on the noise archive) | GPU (2x T4), internet | ImageNet Object Localization Challenge data | about 4.5 hours |
| `g4_imagenet_c_digital.ipynb` (G4) | GPU (2x T4), internet | ImageNet Object Localization Challenge data | about 2 hours |
| `g5_wildlife_camera_cell_image.ipynb` (G5) | GPU (2x T4), internet | none | about 1-1.5 hours |
| `g6_product_reviews_online_comments.ipynb` (G6) | GPU (2x T4), internet | none | about 2 hours |
| `g6b_online_comments.ipynb` (G6b, CivilComments only) | GPU (2x T4), internet | none | about 1 hour |
| `g7_more_image_models.ipynb` (G7) | GPU (2x T4), internet | ImageNet Object Localization Challenge data; predictions of R1 and R2 | about 2 hours |
| `g8_llm_mmlu.ipynb` (G8) | GPU (2x T4), internet | none | about 4 hours |
| `r1b_tabular_seeds.ipynb` (R1b) | CPU, internet | predictions of R1 and R2 | about 3 hours |
| `runs/c1_*.ipynb` | CPU | predictions of R1, R1b, R2, G5, G6, G6b and G8 | about 3 hours |
| `runs/c2a_*.ipynb` | CPU | predictions of R1, R1b and R2 | about 2 hours |
| `runs/c2b_*.ipynb` | CPU | predictions of R1b, G5, G6, G6b and G8, and the results of C2a | about 1.5 hours |
| `runs/c3_*.ipynb` | CPU | predictions of R1, R1b and R2 | about 3 hours |
| `runs/c4a_*`, `c4b_*`, `c5a_*`, `c5b_*` | CPU | predictions of G1, G2, G3 and G4; C5b also needs the results of the other three | about 2 to 3 hours each |
| `runs/c4c_*.ipynb` | CPU | predictions of G1 to G4 | about 6.5 hours |
| `runs/c5c_*.ipynb` | CPU | predictions of R2 and G7 | about 2.5 hours |
| `runs/c5d_*.ipynb` | CPU | all predictions, and the results of C1 to C5c | about 2.5 hours |

The same steps from a shell:

```bash
pip install numpy scipy pandas scikit-learn xgboost lightgbm matplotlib transformers tokenizers
python test_cpshift.py && python test_methods.py && python test_e3.py && python test_e1_fresh.py && python test_fetch_predictions.py && python test_e4.py && python test_imagenet_c.py && python test_wilds.py && python test_wilds_text.py && python test_image_models.py && python test_llm_mmlu.py && python test_tabular_seeds.py
python test_methods_c.py && python test_c1.py && python test_c2.py && python test_c3.py && python test_c4.py && python test_conf_ot.py && python test_c4c.py && python test_e7_combine.py && python test_aline.py && python test_c5c.py && python test_c5d.py

# tabular (run R1, E1, E3)
python build_tabular_cache.py --raw-dir data/raw --cache-dir caches
python e1_sanity.py --cache-dir caches --out-dir results/e1
python e3_shift_damage.py --cache-dir caches --out-dir results/e3 --e1-summary results/e1/e1_summary.csv
pip install xgboost==3.4.1 lightgbm==4.6.0 scikit-learn==1.6.1 catboost==1.2.10
python build_tabular_seeds.py --raw-dir data/raw --r1-dir caches --cache-dir caches_r1b --report-dir results/tabular_seeds

# images (run R2, E1, E3, E2; GPU)
pip install torch torchvision open_clip_torch
python build_image_cache.py --out-dir . --imagenet-root /path/to/imagenet-object-localization-challenge
python build_image_models.py --out-dir . --imagenet-root /path/to/imagenet-object-localization-challenge \
    --r2-dir /path/to/r2/raw_logits --report-dir results/image_models

# language models (run G8; GPU)
python build_llm_mmlu.py --out-dir . --report-dir results/llm_mmlu
python e1_sanity.py --cache-dir caches --out-dir results/e1_images
python e3_shift_damage.py --cache-dir caches --out-dir results/e3_images --e1-summary results/e1_images/e1_summary.csv
python e2_reproduction.py --raw-dir raw_logits --out-dir results/e2 --e3-summary results/e3_images/e3_summary.csv

# E1b and E4 (prediction files of runs R1 and R2 in r1/ and r2/)
python e1_fresh_splits.py --cache-dir r2/caches --out-dir results/e1_fresh --pattern 'imagenet*__*.npz' \
    --seed0-summary r2/results/e1_images/e1_summary.csv
python e4_label_free.py --cache-dir r1/caches r2/caches --features-dir r1/caches --out-dir results/e4

# ImageNet-C, one family per run (G1 also writes the clean control; GPU)
python build_imagenet_c.py --family noise --clean --out-dir . --imagenet-root /path/to/imagenet-object-localization-challenge \
    --report-dir results/imagenet_c_noise
python build_imagenet_c.py --family blur --protocol-check 10000 --out-dir . \
    --imagenet-root /path/to/imagenet-object-localization-challenge --report-dir results/imagenet_c_blur
python build_imagenet_c.py --family noise --protocol-only --protocol-check 10000 --out-dir . \
    --imagenet-root /path/to/imagenet-object-localization-challenge --report-dir results/imagenet_c_noise_protocol

# WILDS (GPU; downloads the official archives and checkpoints)
python build_wilds.py --out-dir . --report-dir results/wilds
python build_wilds_text.py --datasets amazon --out-dir . --report-dir results/wilds_text
python build_wilds_text.py --datasets civilcomments --out-dir . --report-dir results/wilds_text_civil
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
| [ImageNet-C](https://zenodo.org/records/2235448) | 1,000 | - | the 50,000 validation images under 15 kinds of degradation at 5 strengths |
| [iWildCam v2.0](https://huggingface.co/datasets/pangwei/wilds-iwildcam) (WILDS; camera-trap photos, CDLA-Permissive-1.0) | 182 | ID validation and test (cameras seen in training) | OOD validation and test (new camera locations) |
| [RxRx1 v1.0](https://huggingface.co/datasets/pangwei/wilds-rxrx1) (WILDS; cell microscopy, CC BY-NC-SA 4.0) | 1,139 | ID test (experiments seen in training) | OOD validation and test (new experimental batches) |
| [Amazon v2.1](https://huggingface.co/datasets/pangwei/wilds-amazon) (WILDS; product reviews, research use only as the original authors request) | 5 star ratings | ID validation and test (reviewers seen in training) | OOD validation and test (new reviewers) |
| [CivilComments v1.0](https://huggingface.co/datasets/pangwei/wilds-civilcomments) (WILDS; online comments, CC0) | toxic or not | validation | test; 16 groups by identity mention and label |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) (multiple-choice questions, MIT) | 4 answer letters | test questions of three of the four categories | test questions of the fourth category (14,042 test questions in 57 subjects) |

The tabular datasets are from the UCI Machine Learning Repository (CC BY 4.0); ImageNet-C is CC BY 4.0. ImageNet
is used under its terms for non-commercial research; no images are stored or redistributed, only model predictions. For Amazon and CivilComments no review or comment text is stored, only predictions and the non-text metadata.

Model weights (run G7) come from torchvision (under the licences it lists; the SWAG weights of RegNetY-16GF and
ViT-B/16 are CC BY-NC 4.0, non-commercial) and OpenAI CLIP (MIT), each file pinned by its hash; ImageNet-V2 and ImageNet-Sketch
are read at a pinned Hugging Face revision and checked by SHA-256. The language models of run G8 are Qwen3-4B-Base and Qwen3-1.7B-Base
(Apache-2.0), Phi-4-mini-instruct (MIT) and Falcon3-3B-Base (TII Falcon-LLM License 2.0), each read at a pinned
revision with every file checked; only their answer-letter logits are stored.

## Methods compared

| Method | Reference |
|---|---|
| Split conformal prediction (LAC, APS and RAPS scores) | Sadinle et al. 2019; Romano et al. 2020; Angelopoulos et al. 2021 |
| QTC | [Yilmaz and Heckel 2022](https://doi.org/10.48550/arXiv.2210.04166) |
| ECP-1, ECP-2 | [Kasa et al. 2025](https://arxiv.org/abs/2406.01416) |
| PC-hard, PC-ST (pseudo-calibration) | [Siahkali et al. 2026](https://doi.org/10.48550/arXiv.2602.14913) |
| SFCP, without its adaptation step | Angelman et al. 2025 |
| WCP (weighted conformal prediction) | Tibshirani et al. 2019 |
| LS-CP (label-shift conformal prediction) | Podkopaev and Ramdas 2021; Saerens et al. 2002 |
| Conf-OT (failed its check, left out of all tests) | [Correia and Louizos 2025](https://doi.org/10.52202/085713-5278) |

## Registered plans

| Plan | Covers | Registered |
|---|---|---|
| [osf.io/672jr](https://osf.io/672jr) | E4 | 12 November 2026, before E4 |
| [osf.io/584gf](https://osf.io/584gf) | all later analyses (runs C1 to C5d) | 6 December 2026, before C1 |

Copies are in `preregistration/`. In the first round 16 of 18 judgements went as predicted, and in the second round
41 of 73. [`preregistration/DEPARTURES.md`](preregistration/DEPARTURES.md) lists every departure from the plans.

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

M. Uzzam, Can conformal prediction be repaired without labels? A pre-registered test across data types, 2026.
Manuscript.

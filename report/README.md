# Report results: `auc_regression_head_report.pdf`

Scripts that reproduce every result of the report (regression head, main vs. sham models).
They read the evaluated predictions in `runs/` and write
all their outputs (JSON, CSV, NPY/NPZ and figures) to `results/`, which is created automatically.

**One command:** `bash run_all.sh` (runs every step below, one job at a time, with `nice -n 10`).
Step 16 rebuilds the exact evaluation crops from the image dataset and is the heaviest (hours).

## Setup: paths

Copy `.env.example` to `.env` and set the paths for your machine (`.env` is not shared, see `.gitignore`).
All scripts read their paths through `paths.py`; `run_all.sh` reads `PYTHON` from `.env`.

| Variable | What it points to | Used by |
|---|---|---|
| `PYTHON` | Python with torch, numpy, pandas, scikit-learn, scipy, scikit-image, matplotlib | `run_all.sh` |
| `DATASETS_DIR` | image dataset, folder containing `Familly_split_<condition>/` | `hist_features.py` (crop rebuild for 7.6) |
| `PROJECT_ROOT`, `RUNS_DIR` | optional: default to this repository and its `runs/` | almost every script |
| `LABELS_JSON`, `DIMORPHISM_DIR` | optional: default to `configs/labeltoname.json` and `data/dimorphism/` in this repository | sections 1–8; 9.3, 9.5 |

The predictions are read from `runs/{main,sham}_fold{0,1,2}/eval/predictions.pkl` (plus `metrics.csv`,
`manifest.json`); `hist_features.py` also imports the training/evaluation code in `src/`.

## Steps and where each result appears in the report

| # | Script | Writes (in `results/`) | Report part |
|---|---|---|---|
| 1 | `compute_regression_bootstrap.py` | `regression_bootstrap.json` | sections 1–3 tables (AUC, &Delta;, main &minus; sham, intervals) |
| 2 | `compute_regression_benchmark.py` | `summary_slope_heatmap_reg.png`, `reference_noncum_reg_main.png` | section 5 (specialization) figures |
| 3 | `make_losses_json.py` | `losses.json` | loss values |
| 4 | `plot_loss_curves.py` | `loss_curves.png` | loss figure |
| 5 | `crop_sampling.py` | `crop_sampling.csv` | crop sampling check under the loss figure: AUC per habitat and macro for each bag composition, &Delta; vs. the trained bag (sham, fold 0) |
| 6 | `cross_output_check.py` | `cross_output_check.json` | 4.1 (Marine Intertidal), appendix A.1 |
| 7 | `nonforest_check.py` | `nonforest_check.json` | not in the report any more ("not forest" baseline per habitat; section 4 intro states the effect) |
| 8 | `pairwise_check.py` | `pairwise_check.json` | 4.1 pairwise matrix |
| 9 | `pairwise_overlap.py` | `pairwise_overlap.{csv,json,png}` | 4.1 "Why are some pairs hard?": label overlap (per pair and per direction) and pairwise AUC on birds using only one of the two habitats, change vs. all birds (report: matrix of the per-direction overlap and matrix of the pure-bird AUCs from the CSV, and the PNG: AUC on all birds against overlap, with a linear fit) |
| 9b | `mixed_birds.py` | `mixed_birds_{pairs,track}.csv`, `mixed_birds.json` | 4.1 below the pure-bird matrix: pairwise AUC on mixed birds only vs. pure birds, and rank correlation between label share and output among users (main) |
| 10 | `habitat_gradient.py` | `habitat_gradient.json`, `habitat_pca_{main,sham}.png` | 4.1 PCA of the labels and of the outputs, with the five groups (`habitat_pca_{main,sham}.png`); also writes, not in the report, the five-group PCA, the clustering of the habitat centres (labels vs. outputs) and the pair-by-pair correlations (`habitat_gradient_*.png`, `habitat_pairs_*.png`) |
| 11 | `copresence_check.py` | `copresence_check.json` | 4.2 second habitat (the atypicality control it also computes, 1 &minus; A output and B / (1 &minus; A), is no longer in the report; `MODELS=sham` to run one model) |
| 12 | `copres_baseline.py` / `main` | `copres_baseline{,_main}.json` | not in the report any more ("is detection specific?" check, sham / main) |
| 12b | `ancestry_check.py` | `ancestry_check.{csv,json}` | 4.3 plumage or ancestry: order baseline (mean label of the training birds of the same order, from `data/family_order.json`) and the model's AUC within orders and within families (main) |
| 12c | `order_probe.py` | `order_probe.{csv,json}` | section 6: logistic regression on the bag feature predicting the order (families held out, 3 folds pooled, features standardized per fold); AUC per order against all other birds, against birds of its own main habitat group, and against other Sea birds only (main, from `extract_features.py`; `order_probe.py auc` recomputes the AUCs from the saved `order_probe_pred.npz`) |
| 13 | `within_bird_check.py` | `within_bird_check.json` | 4.4 and appendix A.3 (which habitat dominates within a bird) |
| 14 | `group_ablation.py` | `group_ablation.json` | 7.1 summary over pairs, 7.2–7.5 group pairs under every ablation (per ablation type) |
| 15 | `group_ovr_ablation.py main` / `presence` | `group_ovr_ablation_{main,presence}.json` | 7.1 group AUCs, 7.8 group cue profiles (change and share of the signal lost) |
| 16 | `hist_features.py` / `A2` | `hist_stems.npy`, `hist_crop_chunks{,_A2}/` | colour histograms of the exact 16 evaluation crops (clean / A2) |
| 17 | `hist_baseline.py crops` / `crops L` / `crops ab` / `crops_A2` / `crops_A2 L` | `hist_baseline_*.json`, `hist_pred_crops*_mlp.npy` | 7.6 histogram models (colour + lightness, lightness only, colour only; on A2) |
| 18 | `hist_compare.py` | `hist_compare.json` | 7.6 colour vs. lightness |
| 19 | `hist_group_ovr.py` | `hist_group_ovr_main.json` | 7.6 group level, 7.8 second table |
| 20 | `hist_per_habitat.py` | `hist_per_habitat.json` | 7.6 habitat level |
| 21 | `pattern_only.py` | `pattern_only.json` | 7.6 sources on their own (A2 = pattern only) |
| 22 | `hist_a2_check.py` | `hist_a2_check.json` | 7.6 check: histogram model on the A2 crops (pooled and within-fold AUC) vs. the network on A2 |
| 23 | `texture_check.py` | `texture_check.json` | 7.6 network vs. histogram within each channel |
| 24 | `attention_position.py` | `attention_position.{csv,png}` | 8.1 attention along the body (head &rarr; tail) and in height (top &rarr; bottom) per crop size, per view, family-bootstrap CIs (main, 3 folds, from `extract_features.py`) |
| 25 | `crop_attention.py` | `crop_attention.json`, `crop_attention_{pooling,second}.csv` | 8.2 attention by crop size, 8.3 single crops and equal weights vs. the bag, on clean images and under seven ablations (`cond_<name>.npz`), 8.4 second habitat: bag vs. mean of the crops' votes, median AUC over the cells (main, 3 folds, from `extract_features.py`) |
| 25b | `pooling_check.py` | `pooling_check.{csv,json}` | 8.3 why equal weights match the attention: feature norms and their link with the attention, norm-equalized mean, crop similarity, shuffled / inverted attention, mean of votes (main, clean, 3 folds, from `extract_features.py`) |
| 26 | `sex_view_check.py` | `sex_view_check.json` | 9.1–9.2 subset sizes |
| 27 | `sex_dimorph.py` | `sex_dimorph.json` | 9.3 tertiles |
| 27b | `dimorph_robust.py` | `dimorph_robust.json` | 9.3 robustness: tertiles on species with at least 3 images per sex, and the most extreme species |
| 28 | `sex_groups.py` | `sex_groups.json` | 9.1–9.3 group AUCs (clean) |
| 29 | `viewsex_groups.py` | `viewsex_groups.json` | 9.2 view &times; sex (clean) |
| 30 | `ablation_subsets_groups.py` / `viewsex` | `ablation_subsets_groups{,_viewsex}.{json,npz}` | 9.4–9.5 ablation costs per subset (bootstrap draws) |
| 31 | `spatial_subsets.py` | `spatial_subsets.{json,npz}` | 9.4–9.5 spatial-structure upper bound |

Not in `run_all.sh` (GPU, one run at a time): inputs of step 5 (`variance_crop*.py`, run on `sham_fold0`) and of steps 12c and 24–25 (`extract_features.py`, run on `main_fold{0,1,2}`: about 25 min and 0.5–0.8 GB per fold for the clean images; `--conditions` adds a few minutes and about 40 MB per fold and ablation):
- `variance_crop.py --checkpoint ../runs/<run>/checkpoints/best.pt --fold <k>` scores the clean images of one fold with 10 independent crop draws of the trained bag (8 small + 8 large) and writes `predictions_variance.pkl` and `summary_variance.csv` to `runs/<run>/eval/`.
- `variance_crop_alternative_number_of_crops.py --checkpoint ../runs/<run>/checkpoints/best.pt --fold <k>` scores the same images with other bags (8 small, 8 large, 4 + 4, 16 + 16; 3 draws each, same seeds) and writes `predictions_<bag>.pkl` and `summary_<bag>.csv` to `runs/<run>/eval/n_crops/`.
- `extract_features.py --checkpoint ../runs/<run>/checkpoints/best.pt --fold <k>` saves, for every clean image of the fold, the attention of each crop, its box `(size, y, x)` in the image, its feature (backbone output, 384 values, float16) and the final feature of the bag (attention-weighted mean of the crop features, what the heads read), with the outputs, labels and families, to `runs/<run>/eval/features/eval.npz` (the evaluation crops of `evaluate.py`). With `--draws N`, the crop draws 0..N-1 of `variance_crop.py` instead (`draw<k>.npz`). With `--conditions A1,A2,A7,A5,A4_theta0_L41,A3_h16_r1,A3_h1_r1` (the ones step 25 reads), the same evaluation crops under these ablations, in a light file per ablation (`cond_<name>.npz`: attention, boxes, bag output, the vote of each crop alone and the output with equal weights; no features).

Exploration, not in the report: `habitat_gradient_ablations.py` projects the main model's outputs under every ablation (except the single-colour A6) on the clean PCA axes of step 10 and writes `habitat_gradient_ablations_main.{png,json}` (spread kept and 5 groups per condition).

Shared code (imported, not run on its own): `svlib.py` (loading, family bootstrap and AUCs, habitat groups,
ablation conditions, section 9 subsets), `paths.py` (paths from `.env`).

Statistics everywhere: 500 bootstrap resamples of whole families (seed 12345), 95% percentile intervals;
paired comparisons use the same resamples. In the report, an AUC whose interval includes 0.5 is called
*chance* if the interval is within &plusmn;0.08 and *uncertain* if it is wider.

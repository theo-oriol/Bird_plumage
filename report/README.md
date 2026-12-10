# Report results

Scripts that produce every result of the report (`results/report.pdf`), for the main model (trained under
ablation) and its sham twin (trained on clean images only). They read the evaluated runs in `runs/` and write their
outputs to `results/`, created automatically: every number, table and figure of the report comes from these files.
This folder produces the results and every table and figure of the report, not the document: the PDFs are written
from `results/data/` outside the repository.

`results/` is the folder to hand over (its `README.md`, copied from `results_README.md`, describes every file):

```
results/
  report.pdf, protocols.pdf      the report and its companion document
  data/                          JSON / CSV / NPZ read by the report (about 2 MB)
  report_items/                  every table (CSV) and figure (SVG) of the report, and index.html showing them all
  intermediate/                  large regenerable inputs: crop histograms, histogram-model and probe predictions (about 1.5 GB)
```

## Quick start: one command

Once `.env` is filled in (see Setup), this is all there is to run:

```bash
cd report
bash run_all.sh
```

It runs every step of the table below in order, one job at a time (`nice -n 10`), and rewrites all of `results/`:
`data/`, `intermediate/` and `report_items/` (every table and figure of the report). No script has to be run by hand.
It reads the outputs of the GPU steps (features, crop draws), which already sit in the runs folders: rerun those only
for new runs (see "GPU steps" below). It stops at once with a message if `.env` is missing or a run is not found.

## Setup

Copy `.env.example` (repository root) to `.env` and set the paths for your machine (`.env` is not shared).
All scripts read their paths through `paths.py`.

| Variable | What it points to | Used by |
|---|---|---|
| `PYTHON` | Python with torch, numpy, pandas, scikit-learn, scipy, scikit-image | `run_all.sh` |
| `DATASETS_DIR` | image dataset, folder containing `Familly_split_<condition>/` | the GPU steps and `hist_from_boxes.py` (they rebuild the crops) |
| `RUNS_DIR` | the evaluated runs: `main_fold{0,1,2}` and `sham_fold{0,1,2}` (folders or symlinks, see below); default `runs/` of this repository | every script |
| `PROJECT_ROOT` | optional: default to this repository | every script |
| `LABELS_JSON`, `DIMORPHISM_DIR` | optional: default to `configs/labeltoname.json` and `data/dimorphism/` | every script; section 8 |
| `AOH_DIR` | the sham runs trained on AOH labels, `att_strip_sham_aoh_fold{0,1,2}`; default `$RUNS_DIR/../aoh` | `aoh_check.py` |

### Which models the report describes

The scripts never name a training run: they read `$RUNS_DIR/main_fold{k}` and `$RUNS_DIR/sham_fold{k}`. Make these
symlinks to the runs to report, for example

```bash
mkdir -p runs/strip && cd runs/strip
for k in 0 1 2; do
  ln -sfn ../att_strip_a3bag_main_fold$k main_fold$k   # main: trained under ablation
  ln -sfn ../att_strip_sham_fold$k sham_fold$k         # sham: same model trained on clean images only
done
```

then set `RUNS_DIR=/path/to/runs/strip` and `AOH_DIR=/path/to/runs/aoh` in `.env`. To report another model, change
the links and rerun `run_all.sh`: no script has to change. Check before a long run:

```bash
set -a; . ../.env; set +a; ls -l "$RUNS_DIR" "$AOH_DIR"
```

The predictions are read from `$RUNS_DIR/{main,sham}_fold{0,1,2}/eval/predictions.pkl` (the loss figure of the report
reads `metrics.csv` of the same runs). AUCs only compare images of the same fold (each fold has its own model) and are summed over the folds;
intervals come from 500 bootstrap resamples of whole families (seed 12345), the same resamples everywhere, so
differences are paired.

## GPU steps (only for new runs, before run_all.sh)

From `report/`, with the Python of `.env` (`PYTHON`) and `DATASETS_DIR` set (the crops are rebuilt from the images):

```bash
cd report
export KMP_AFFINITY=disabled
PY=$(grep '^PYTHON=' ../.env | cut -d= -f2-); PY=${PY:-python}
RUNS_DIR=$("$PY" -c "from paths import RUNS_DIR; print(RUNS_DIR)")   # same reading of .env as the scripts

# 1. Features per crop, main model, three folds, the conditions the report reads (about 10 h, 15 GB)
for k in 0 1 2; do
  "$PY" ../scripts/extract_features.py --checkpoint "$RUNS_DIR/main_fold$k/checkpoints/best.pt" --fold $k \
    --conditions reference,A1,A2,A7,A5,A4_theta0_L41,A3_h16_r1,A3_h1_r1
done

# 2. Crop draws and other bags, sham model, fold 0
"$PY" variance_crop.py --checkpoint "$RUNS_DIR/sham_fold0/checkpoints/best.pt" --fold 0
"$PY" variance_crop_alternative_number_of_crops.py --checkpoint "$RUNS_DIR/sham_fold0/checkpoints/best.pt" --fold 0
```

- `extract_features.py` writes, for each image, the boxes `(size, y, x)`, attention and feature of each crop, the bag
  feature (what the heads read), the outputs of the two heads, the output of each crop alone and with equal weights, in
  `$RUNS_DIR/main_fold<k>/eval/features/eval.npz` (clean) and `cond_<condition>.npz`. About 25 min and 0.6 GB per fold
  and condition. A file that already has every key is skipped: after a crash, rerun the same command.
  Other options: `--conditions all` (the default: clean, the 22 fixed ablations and the 8 A6 removals, about 39 h),
  any comma-separated names (`A6_blue,A3_h4_r1`; an unknown name prints the valid ones), `--no-crop-features`
  (12 times smaller, but `order_probe.py` and `hist_from_boxes.py` need the crop features), `--limit 50` (smoke test,
  `*_smoke.npz`), `--draws N` (the crop draws of `variance_crop.py`, `draw<k>.npz`). See the script's header.
- `variance_crop*.py`: the fold-0 images scored with 10 draws of the trained bag and with other bags (8 small, 8 large,
  4 + 4, 16 + 16), in `$RUNS_DIR/sham_fold0/eval/` and `$RUNS_DIR/sham_fold0/eval/n_crops/`.

## Steps and where each result appears

| Section | Script | Writes (in `results/data/`, histograms and their predictions in `results/intermediate/`) | Content |
|---|---|---|---|
| Methods | `crop_sampling.py` | `crop_sampling.csv` | crop sampling check (from the `variance_crop*` predictions) |
| 0 | `aoh_check.py` | `aoh_check.json` | sham model trained on AOH labels against the PHA models, clean images |
| 1, A | `compute_regression_bootstrap.py` | `regression_bootstrap.json` | AUC per habitat under every ablation, &Delta;, main &minus; sham |
| 2 | `pairwise_check.py` | `pairwise_check.json` | pairwise AUC between main habitats |
| 2 | `pairwise_overlap.py` | `pairwise_overlap.{csv,json}` | label overlap per pair, AUC on pure birds |
| 2 | `mixed_birds.py` | `mixed_birds{,_pairs,_track}.*` | AUC on mixed birds; output against label share |
| 2 | `habitat_gradient.py` | `habitat_gradient.json` | habitat centres in PCA space (labels, outputs), groups |
| 3 | `copresence_check.py` | `copresence_check.json` | second habitat among the birds of one habitat, with the atypicality control |
| 4 | `compute_regression_benchmark.py` | `regression_benchmark.json` | AUC by share of the habitat; slopes under ablation |
| 5 | `ancestry_check.py` | `ancestry_check.{csv,json}` | order alone; the model within orders and families |
| 5 | `order_probe.py` | `order_probe.{csv,json}`, `order_probe_pred.npz` | order predicted from the bag feature (needs `eval.npz`) |
| 6 | `group_ovr_ablation.py main` / `presence` | `group_ovr_ablation_{main,presence}.json` | group AUC under every ablation |
| 6 | `hist_from_boxes.py` / `--condition A2` | `hist_boxes/{eval,cond_A2}_fold<k>.npz` | colour and lightness histograms of the 16 crops the model saw (rebuilt through the evaluation pipeline, checked against the saved boxes) |
| 6 | `hist_baseline.py crops` / `crops L` / `crops ab` / `crops_A2` / `crops_A2 L` | `hist_pred_crops*_mlp.npy`, `hist_baseline_*.json` | histogram models (colour + lightness, lightness only, colour only; on A2 crops) |
| 6 | `hist_compare.py` | `hist_compare.json` | histogram models against the network, 3 levels, paired differences |
| 7 | `attention_position.py` | `attention_position.csv` | attention by position along the body and in height |
| 7 | `crop_attention.py` | `crop_attention.json`, `crop_attention_{pooling,second}.csv` | single crops, equal weights and the 15 least attended crops against the bag; second habitat without attention |
| 8 | `sex_groups.py`, `viewsex_groups.py` | `sex_groups.json`, `viewsex_groups.json` | group AUC per view, sex and dimorphism tertile |
| 8 | `dimorph_robust.py` | `dimorph_robust.json` | dimorphism tertiles on species with at least 3 images per sex |
| 8 | `ablation_subsets_groups.py` | `ablation_subsets_groups.{json,npz}` | ablation costs per view, sex, tertile |
| 8 | `spatial_subsets.py` | `spatial_subsets.{json,npz}` | arrangement upper bound per subset |
| all | `report_items.py` | `results/report_items/` | every table and figure of the report, drawn by the report's code (run last) |

Shared code (imported, not run on its own): `svlib.py` (loading, family bootstrap and AUCs, habitat groups,
ablation conditions, subsets), `paths.py` (paths from `.env`), `pdf_items/` (the sections of the report that draw its
tables and figures, used by `report_items.py`; a copy of the PDF builder's, keep the two in step).

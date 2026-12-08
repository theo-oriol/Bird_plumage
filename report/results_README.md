# Results: plumage and habitat benchmark

Everything needed to read the benchmark and check its numbers. The files of `data/` and `intermediate/` are produced by
the scripts of `report/` (`run_all.sh`); nothing is edited by hand. The two PDFs are written from `data/`.

## Documents

| File | What it is |
|---|---|
| `report.pdf` | The report: results, tables and figures (sections 0 to 8, appendices A and B) |
| `protocols.pdf` | Companion document: the protocol of every experiment (data, procedure, measures, statistics, script) |

Models: *main* = trained under ablation, *sham* = the same model trained on clean images only. Every AUC compares
images of the same fold; every interval is a 95% family-bootstrap interval (500 resamples, the same everywhere).

## `data/`: the numbers behind the report

Every number, table and figure of the report is read from these files.

| Section | Files | Content |
|---|---|---|
| Methods | `crop_sampling.csv` | macro AUC with other crop bags (fold 0, sham) |
| 0 | `aoh_check.json` | sham trained on AOH labels against the PHA models, clean images |
| 1, A | `regression_bootstrap.json` | AUC per habitat, clean and under every ablation, both models, with intervals |
| 2 | `pairwise_check.json` | pairwise AUC matrix (main habitat A against B) |
| 2 | `pairwise_overlap.{csv,json}` | label overlap per pair and per direction; AUC on pure birds |
| 2 | `mixed_birds.json`, `mixed_birds_pairs.csv`, `mixed_birds_track.csv` | AUC on mixed birds; output against label share |
| 2 | `habitat_gradient.json` | habitat centres in PCA space (labels, outputs), groups |
| 3 | `copresence_check.json` | second habitat among the birds of one habitat, with the atypicality control |
| 4 | `regression_benchmark.json` | AUC by share of the habitat; slopes under every ablation |
| 5 | `ancestry_check.{csv,json}` | order alone; the model within orders and families |
| 5 | `order_probe.{csv,json}` | order predicted from the model's bag feature |
| 6 | `group_ovr_ablation_main.json`, `group_ovr_ablation_presence.json` | group AUC under every ablation (main group / presence) |
| 6 | `hist_compare.json` | histogram models against the network, three levels, paired differences |
| 7 | `attention_position.csv` | attention by position along the body and in height |
| 7 | `crop_attention.json`, `crop_attention_pooling.csv`, `crop_attention_second.csv` | attention per crop size, poolings (including the 15 least attended crops), second habitat |
| 8 | `sex_groups.json`, `viewsex_groups.json` | group AUC by view and sex, female − male by dimorphism tertile |
| 8 | `dimorph_robust.json` | the dimorphism result on species with at least 3 images per sex |
| 8 | `ablation_subsets_groups.{json,npz}`, `spatial_subsets.{json,npz}` | cue costs per view, sex and dimorphism (`.npz`: bootstrap draws for the intervals) |

## `figures/`: the figures of the report

Drawn from `data/` (figure 1: from `metrics.csv` of the runs) by `figures.py`, identical to those of `report.pdf`.

| File | Figure |
|---|---|
| `fig1_loss.svg` | 1. Training and validation loss per epoch, main and sham (mean of the folds, band: min to max) |
| `fig2_macro_auc.svg` | 2. Macro AUC on clean images and under the main ablations, both models |
| `fig3_overlap_auc.svg` | 3. Label overlap of each pair of habitats against its pairwise AUC (main model) |
| `fig4_habitat_pca.svg` | 4. Habitat centres on the first two PCA axes of the labels and of the model outputs |
| `fig5_auc_by_share.svg` | 5. AUC by share of the habitat, one panel per habitat |
| `fig6_attention_position.svg` | 6. Attention by crop position, along the body and in height |

## `intermediate/`: large files, regenerable

Not read by the report directly; inputs of the scripts above. About 1.5 GB: can be left out when sharing only the
results.

| Files | Content |
|---|---|
| `hist_boxes/{eval,cond_A2}_fold{0,1,2}.npz` | per image: crop boxes and colour, lightness and joint histograms of the 16 crops the model saw |
| `hist_pred_crops*_mlp.npy`, `hist_baseline_crops*.json` | predictions and fit logs of the histogram models (all, lightness, colour; clean and A2) |
| `order_probe_pred.npz` | order probabilities of the order probe |

## Regenerating

From `report/`: `bash run_all.sh` (paths in `.env`, see `report/README.md`) rewrites `data/`, `figures/` and `intermediate/`.

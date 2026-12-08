from common import table, tr

# ── Settings ─────────────────────────────────────────────────────────────────
# Appendix B: which script produces which result (run in this order by run_all.sh)
SCRIPTS = [
    ("GPU", "scripts/extract_features.py", "runs/&hellip;/eval/features/", "Bag and crop features, attention, crop boxes"),
    ("GPU", "variance_crop.py, variance_crop_alternative_number_of_crops.py", "predictions per crop draw", "Methods"),
    ("Methods", "crop_sampling.py", "crop_sampling.csv", "Crop sampling table"),
    ("0", "aoh_check.py", "aoh_check.json", "AOH against PHA labels"),
    ("1, A", "compute_regression_bootstrap.py", "regression_bootstrap.json", "AUC per habitat, every ablation"),
    ("2", "pairwise_check.py", "pairwise_check.json", "Pairwise AUC matrix"),
    ("2", "pairwise_overlap.py", "pairwise_overlap.csv/json", "Label overlap, pure birds"),
    ("2", "mixed_birds.py", "mixed_birds*.csv/json", "Mixed birds"),
    ("2", "habitat_gradient.py", "habitat_gradient.json", "Habitat centres, groups"),
    ("3", "copresence_check.py", "copresence_check.json", "Second habitat"),
    ("4", "compute_regression_benchmark.py", "regression_benchmark.json", "AUC by share of the habitat"),
    ("5", "ancestry_check.py", "ancestry_check.csv/json", "Order alone, within lineages"),
    ("5", "order_probe.py", "order_probe.csv/json", "Order from the features"),
    ("6", "group_ovr_ablation.py [main|presence]", "group_ovr_ablation_*.json", "Group AUC under ablation"),
    ("6", "hist_from_boxes.py [--condition A2]", "hist_boxes/*.npz", "Histograms of the crops the model saw"),
    ("6", "hist_baseline.py crops|crops_A2 [L|ab]", "hist_pred_*.npy, hist_baseline_*.json", "Histogram models"),
    ("6", "hist_compare.py", "hist_compare.json", "Histograms against the network"),
    ("7", "attention_position.py", "attention_position.csv", "Attention by position"),
    ("7", "crop_attention.py", "crop_attention*.csv/json", "What the attention adds"),
    ("8", "sex_groups.py, viewsex_groups.py", "sex_groups.json, viewsex_groups.json", "Views, sexes, dimorphism"),
    ("8", "dimorph_robust.py", "dimorph_robust.json", "Dimorphism, robustness"),
    ("8", "ablation_subsets_groups.py", "ablation_subsets_groups.json/npz", "Cues per view, sex, dimorphism"),
    ("8", "spatial_subsets.py", "spatial_subsets.json/npz", "Arrangement per subset"),
]


def section():
    rows = [tr(sec, [f"<td class=l><code>{s}</code></td>", f"<td class=l>{o}</td>", f"<td class=l>{w}</td>"])
            for sec, s, o, w in SCRIPTS]
    tab = table("t_scripts", "Scripts of report/ and what they produce (in results/data/; histograms and histogram-model predictions in results/intermediate/).",
                ["Section", "Script", "Output", "Content"], rows,
                "Shared code: svlib.py (data, bootstrap, AUCs), paths.py (paths from .env). run_all.sh runs everything in "
                "order; README.md gives the details.", "small")
    return f"""
<section class="sec" id="appB">
<h2><span class=n>B</span>Appendix: how each result is produced</h2>
{tab}
</section>"""

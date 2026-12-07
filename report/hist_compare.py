import json

from svlib import SP, NAMES, GN, PAIRS, load_hist_images, hist_pred, family_auc, three_levels, summary, compare, seed_mean

# ── Settings ─────────────────────────────────────────────────────────────────
# What the colour and lightness histograms carry against the network, at the three levels (10 habitats, 5 groups
# one vs. rest, 10 group pairs), on the same images and the same family resamples (paired differences).
# Histogram models (hist_baseline.py): all = colour + lightness, L = lightness only, ab = colour only; A2, A2_L: the
# same trained and tested on the A2 crops. Network: main and sham model on clean images and under A1, A7, A2, A3 h1.
# Output: results/data/hist_compare.json
CONDS = ["reference", "A1", "A7", "A2", "A3_h1_r1", "A3_h1_r2", "A3_h1_r3"]
DIFFS = [("main_clean", "hist_all"),   # what the histogram lacks: arrangement (upper bound)
         ("main_A1", "hist_L"),        # arrangement in grey, beyond the grey levels
         ("main_A7", "hist_ab"),       # arrangement in colour, beyond the colours
         ("main_A2", "hist_L"),        # light/dark pattern alone vs. lightness distribution alone
         ("main_A2", "hist_ab"),       # light/dark pattern alone vs. colour distribution alone
         ("hist_ab", "hist_L"),        # colour vs. lightness, both without arrangement
         ("hist_all", "hist_ab"), ("hist_all", "hist_L"),
         ("main_h1", "hist_all"),      # same information: how much the network fails on shuffled images
         ("main_A2", "hist_A2"),       # A2 check: what only the arrangement gives on A2 crops
         ("main_A2", "hist_A2_L"),
         ("sham_A1", "hist_L"), ("sham_A7", "hist_ab")]

# ── Load ─────────────────────────────────────────────────────────────────────
H, F, _, net = load_hist_images(("main", "sham"), CONDS)
_, fidx, wauc = family_auc(F)
lv = lambda S: three_levels(H, S, fidx, wauc)  # noqa: E731

# ── AUCs ─────────────────────────────────────────────────────────────────────
R = {f"hist_{k}": lv(hist_pred(s)) for k, s in (("all", ""), ("L", "_L"), ("ab", "_ab"), ("A2", "_A2"), ("A2_L", "_A2_L"))}
for model in ("main", "sham"):
    for k, c in (("clean", "reference"), ("A1", "A1"), ("A7", "A7"), ("A2", "A2")):
        R[f"{model}_{k}"] = lv(net[(model, c)])
seeds = [lv(net[("main", f"A3_h1_r{r}")]) for r in (1, 2, 3)]
R["main_h1"] = {level: seed_mean([s[level] for s in seeds]) for level in seeds[0]}
LEVELS = list(R["main_clean"])

# ── Write ────────────────────────────────────────────────────────────────────
out = {"levels": LEVELS, "names": {"habitats": NAMES, "groups": GN, "pairs": [[GN[a], GN[b]] for a, b in PAIRS]},
       "sources": {k: {level: summary(v[level]) for level in LEVELS} for k, v in R.items()},
       "diffs": {f"{a} - {b}": {level: compare(R[a][level], R[b][level]) for level in LEVELS} for a, b in DIFFS}}
json.dump(out, open(f"{SP}/hist_compare.json", "w"), indent=1)
for k, v in out["sources"].items():
    print(f"{k:12s} " + "  ".join(f"{level} {v[level]['mean']:.3f}" for level in LEVELS))
for k, v in out["diffs"].items():
    print(f"{k:22s} " + "  ".join(f"{level} {v[level]['mean']:+.3f} [{v[level]['mean_ci'][0]:+.3f}, {v[level]['mean_ci'][1]:+.3f}]"
                                  for level in LEVELS))
print(f"wrote {SP}/hist_compare.json")

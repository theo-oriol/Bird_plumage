import gc
import json

import numpy as np
from scipy.stats import linregress, mannwhitneyu
from sklearn.metrics import roc_auc_score

from svlib import SP, NH, NAMES, load_conditions, family_fold

# ── Settings ─────────────────────────────────────────────────────────────────
# Are birds that depend more on a habitat easier to detect? AUC of each habitat output within bins of the
# habitat's label share (0-0.1, ..., 0.9-1): positives = birds whose share falls in the bin, negatives = birds
# that do not use the habitat. Slope = linear fit of the bin AUCs against the bin centre. Main model; AUCs
# within fold (folds weighted by their pairs, as everywhere), no bootstrap (descriptive); per bin, a
# one-sided Mann-Whitney test (bin above non-users).
# Output: results/data/regression_benchmark.json (clean-image curves; slopes under every ablation, A3 seeds averaged)
LO = np.arange(10) / 10
CENTERS = LO + 0.05
CONDS = (["reference", "A1", "A2", "A5", "A7"] + [f"A4_theta{t}_L{l}" for t in (0, 90) for l in (17, 41, 101)]
         + [f"A3_h{h}" for h in (56, 16, 4, 1)]
         + [f"A6_{c}" for c in ("blue", "purple", "red", "yellow", "green", "rufous", "light_brown", "dark_brown")])


# ── Helpers ──────────────────────────────────────────────────────────────────
def fold_auc(y, s, fold):
    # AUC over pairs of the same fold, folds weighted by their number of pairs
    num = den = 0.0
    for k in np.unique(fold):
        m = fold == k
        npairs = y[m].sum() * (~y[m]).sum()
        if npairs:
            num += npairs * roc_auc_score(y[m], s[m])
            den += npairs
    return num / den if den else np.nan


def bins(share, score, fold):
    neg = share == 0
    auc, n, p = np.full(10, np.nan), np.zeros(10, int), np.full(10, np.nan)
    for j, lo in enumerate(LO):
        pos = (share > lo) & (share <= lo + 0.1)
        n[j] = pos.sum()
        if n[j] and neg.any():
            m = pos | neg
            auc[j] = fold_auc(pos[m], score[m], fold[m])
            p[j] = mannwhitneyu(score[pos], score[neg], alternative="greater").pvalue
    return auc, n, p


def slope(auc):
    ok = ~np.isnan(auc)
    return linregress(CENTERS[ok], auc[ok]) if ok.sum() >= 3 else None


def nan_list(x):
    return [None if v != v else float(v) for v in x]


# ── Compute ──────────────────────────────────────────────────────────────────
data = load_conditions("main")
out = {"habitats": NAMES, "bin_lo": LO.tolist(), "reference": {}, "slopes": {}}
for c in CONDS:
    names = [c] if c in data else [k for k in data if k.startswith(c + "_r")]
    sl = []
    for name in names:
        H, S, fold = data[name]["H"], data[name]["S"], family_fold(data[name]["F"])
        row = []
        for h in range(NH):
            auc, n, p = bins(H[:, h], S[:, h], fold)
            lr = slope(auc)
            row.append(np.nan if lr is None else lr.slope)
            if c == "reference":
                r = out["reference"].setdefault(NAMES[h], {})
                r.update(auc=nan_list(auc), n=n.tolist(), p=nan_list(p), slope=None if lr is None else lr.slope,
                         slope_p=None if lr is None else lr.pvalue)
        sl.append(row)
    m = np.nanmean(np.array(sl, float), 0) if sl else None
    out["slopes"][c] = None if m is None else nan_list(m)
    print(c, "missing" if m is None else np.round(m, 2).tolist(), flush=True)
del data
gc.collect()
json.dump(out, open(f"{SP}/regression_benchmark.json", "w"), indent=1)
print(f"wrote {SP}/regression_benchmark.json")

import gc
import json
import pickle

import numpy as np
import pandas as pd

from paths import PROJECT_ROOT
from svlib import BASE, SP, B, CHUNK, NH, NAMES, MIN_SIDE, bootstrap_counts, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Plumage or ancestry? Habitat use and plumage are both shared by related species, so part of the
# AUC may come from "this looks like a lineage that lives in forest". Families are held out, orders
# are not. Main model, clean images of the 3 folds.
#   1. Order baseline: each held-out bird gets the mean habitat label of the training birds of its
#      order (no image). Its AUC = what ancestry above the family alone gives.
#   2. Within-lineage AUC: positives and negatives compared only within the same family (or order),
#      pairs pooled over lineages. Removes everything that differs between lineages.
# Every AUC compares only images of the same fold (each fold has its own model), as in the other scripts.
MODEL = "main"
MIN_FAM_CONTRAST = 5  # habitats kept in the within-family macro: at least 5 families with both sides
ORDER = json.load(open(f"{PROJECT_ROOT}/data/family_order.json"))

# ── Load ─────────────────────────────────────────────────────────────────────
parts = []
for k in range(3):
    df = pickle.load(open(f"{BASE}/{MODEL}_fold{k}/eval/predictions.pkl", "rb"))
    df = df.loc[df.condition_name == "reference", ["stem", "family", "habitat", "reg_prob"]].copy()
    df["fold"] = k
    parts.append(df)
    del df
    gc.collect()
d = pd.concat(parts, ignore_index=True)
H, S = np.stack(d.habitat.to_numpy()).astype(np.float64), np.stack(d.reg_prob.to_numpy()).astype(np.float64)
fam = d.family.to_numpy()
order = np.array([ORDER.get(f.lower(), "unknown") for f in fam])
assert (order != "unknown").all(), sorted(set(fam[order == "unknown"]))
fold = d.fold.to_numpy()
fams = sorted(set(fam))
fidx = np.array([{f: i for i, f in enumerate(fams)}[f] for f in fam])
counts = bootstrap_counts(fams).astype(np.float64)  # [B, families]
print(f"{len(d)} images, {len(fams)} families, {len(set(order))} orders", flush=True)

# ── Order baseline ───────────────────────────────────────────────────────────
# training birds of fold k = the images of the two other folds (3-fold CV over families)
base = np.zeros_like(H)
for k in range(3):
    tr, te = fold != k, fold == k
    means = pd.DataFrame(H[tr]).groupby(order[tr]).mean()
    glob = H[tr].mean(0)
    base[te] = np.stack([means.loc[o].to_numpy() if o in means.index else glob for o in order[te]])
print(f"orders of held-out birds missing from training: {len(set(order[fold == 0]) - set(order[fold != 0]))} (fold 0)", flush=True)


# ── Stratified AUC ───────────────────────────────────────────────────────────
def strat_auc(s, y, groups):
    # AUC over pairs (positive, negative) of the same group only, pooled over groups; family bootstrap
    # weights the images; ties count half
    num, den = np.zeros(B + 1), np.zeros(B + 1)
    W = np.vstack([np.ones((1, len(fams))), counts])  # row 0 = point estimate
    for g in np.unique(groups):
        m = groups == g
        yg = y[m]
        if yg.all() or not yg.any():
            continue
        o = np.argsort(s[m], kind="mergesort")
        s_s, y_s, f_s = s[m][o], yg[o], fidx[m][o]
        starts = np.flatnonzero(np.r_[True, s_s[1:] != s_s[:-1]])
        for i in range(0, B + 1, CHUNK):
            w = W[i:i + CHUNK][:, f_s]
            pg = np.add.reduceat(w * y_s, starts, axis=1)
            ng = np.add.reduceat(w * ~y_s, starts, axis=1)
            below = np.cumsum(ng, axis=1) - ng
            num[i:i + CHUNK] += (pg * (below + 0.5 * ng)).sum(1)
            den[i:i + CHUNK] += pg.sum(1) * ng.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    return r[0], r[1:], den[0]


# ── Per habitat ──────────────────────────────────────────────────────────────
fam_codes = pd.factorize(fam)[0]
ord_codes = pd.factorize(order)[0]
rows = []
for h in range(NH):
    y = H[:, h] > 0
    if min(y.sum(), (~y).sum()) < MIN_SIDE:
        continue
    n_contrast = int(sum(1 for f in np.unique(fam_codes) if 0 < y[fam_codes == f].sum() < (fam_codes == f).sum()))
    rec = {"habitat": NAMES[h], "n_pos": int(y.sum()), "families_with_contrast": n_contrast}
    # strata: the fold; order within the fold; family (a family lies in one fold)
    res = {"model": strat_auc(S[:, h], y, fold), "order_baseline": strat_auc(base[:, h], y, fold),
           "model_within_order": strat_auc(S[:, h], y, ord_codes * 3 + fold),
           "model_within_family": strat_auc(S[:, h], y, fam_codes)}
    all_pairs = res["model"][2]
    for name, (p, bt, npairs) in res.items():
        rec.update({name: p, f"{name}_lo": ci(bt)[0], f"{name}_hi": ci(bt)[1], f"{name}_share_of_pairs": npairs / all_pairs})
        rec[f"_{name}_boot"] = bt
    rows.append(rec)
    print(f"{NAMES[h][:24]:24s} model {rec['model']:.3f}  order baseline {rec['order_baseline']:.3f}  "
          f"within order {rec['model_within_order']:.3f}  within family {rec['model_within_family']:.3f} "
          f"({n_contrast} families with contrast, {rec['model_within_family_share_of_pairs']:.1%} of pairs)", flush=True)

# ── Macro ────────────────────────────────────────────────────────────────────
# all habitats for the plain AUCs; the within-family macro only over habitats with enough families that
# contain both users and non-users (the others have too few within-family pairs)
macro = {}
keep = [r for r in rows if r["families_with_contrast"] >= MIN_FAM_CONTRAST]
for name in ("model", "order_baseline", "model_within_order", "model_within_family"):
    for label, sub in (("all", rows), ("contrast", keep)):
        bt = np.nanmean([r[f"_{name}_boot"] for r in sub], 0)
        macro[f"{name}_{label}"] = {"auc": float(np.mean([r[name] for r in sub])), "lo": ci(bt)[0], "hi": ci(bt)[1]}
for label, sub in (("all", rows), ("contrast", keep)):
    bt_m = np.nanmean([r["_model_boot"] for r in sub], 0)
    for name in ("order_baseline", "model_within_order", "model_within_family"):
        bt = bt_m - np.nanmean([r[f"_{name}_boot"] for r in sub], 0)
        p = macro[f"model_{label}"]["auc"] - macro[f"{name}_{label}"]["auc"]
        macro[f"model_minus_{name}_{label}"] = {"delta": float(p), "lo": ci(bt)[0], "hi": ci(bt)[1]}
print(json.dumps(macro, indent=1), flush=True)

# ── Write ────────────────────────────────────────────────────────────────────
out = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
out.to_csv(f"{SP}/ancestry_check.csv", index=False, float_format="%.4f")
json.dump({"model": MODEL, "B": B, "n_images": len(d), "n_families": len(fams), "n_orders": len(set(order)),
           "min_fam_contrast": MIN_FAM_CONTRAST, "habitats_contrast": [r["habitat"] for r in keep], "macro": macro},
          open(f"{SP}/ancestry_check.json", "w"), indent=1)
print("wrote ancestry_check.{csv,json}")

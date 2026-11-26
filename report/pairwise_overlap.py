import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from svlib import SP, NAMES, NH, EPS, MIN_SIDE, load, arrays, family_auc, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Which habitat pairs are hard for the model, and why: is a low pairwise AUC (pairwise_check.py)
# explained by label overlap (the same birds use both habitats), or do the birds look alike?
# Overlap = share of the pair's images (main habitat A or B) whose label contains both habitats;
# per direction: share of the images of main habitat A whose label also has B (and B with A).
# "Pure" AUC = the same AUC on birds that use A and not B against birds that use B and not A.
MIN_IMG, MIN_FAM = 200, 5  # as in pairwise_check.py
SHORT = {0: "Forest", 1: "Savanna", 2: "Shrubland", 3: "Grassland", 4: "Desert", 5: "Marine Int.",
         6: "Artificial", 7: "Neritic", 8: "Wetlands", 9: "Rocky"}


def pair_rows(H, S, F):
    _, fidx, wauc = family_auc(F)
    main_h, L = H.argmax(1), np.log(S + EPS)
    ok = [h for h in range(NH) if (main_h == h).sum() >= MIN_IMG and len(set(F[main_h == h])) >= MIN_FAM]
    rows = []
    for i, a in enumerate(ok):
        for b in ok[i + 1:]:
            m = (main_h == a) | (main_h == b)
            both = (H[:, a] > 0) & (H[:, b] > 0)
            full, bt_full = wauc(L[m, a] - L[m, b], main_h[m] == a, fidx[m])
            # pure: drop every bird whose label has both habitats
            p = m & ~both
            y = main_h[p] == a
            n_fam = min(len(set(F[p][y])), len(set(F[p][~y])))
            if min(y.sum(), (~y).sum()) >= MIN_SIDE and n_fam >= MIN_FAM:
                pure, bt_pure = wauc(L[p, a] - L[p, b], y, fidx[p])
            else:
                pure, bt_pure = np.nan, np.full_like(bt_full, np.nan)
            rows.append({"a": NAMES[a], "b": NAMES[b], "pair": f"{SHORT[a]}–{SHORT[b]}", "forest_pair": a == 0,
                         "overlap": both[m].mean(), "share_a_uses_b": both[main_h == a].mean(), "share_b_uses_a": both[main_h == b].mean(), "label_corr": np.corrcoef(H[:, a], H[:, b])[0, 1],
                         "n_img": int(m.sum()), "n_img_pure": int(p.sum()),
                         "auc": full, "auc_lo": ci(bt_full)[0], "auc_hi": ci(bt_full)[1],
                         "auc_pure": pure, "auc_pure_lo": ci(bt_pure)[0], "auc_pure_hi": ci(bt_pure)[1],
                         # same family resamples for both, so the difference is paired
                         "delta": pure - full, "delta_lo": ci(bt_pure - bt_full)[0], "delta_hi": ci(bt_pure - bt_full)[1]})
            print(f"  {rows[-1]['pair']:24s} overlap {rows[-1]['overlap']:.2f}  AUC {full:.3f} -> pure {pure:.3f}", flush=True)
    return pd.DataFrame(rows)


def links(t):
    # does overlap predict difficulty, and does removing it help most where overlap is high?
    out = {}
    for name, sub in (("all", t), ("no_forest", t[~t.forest_pair])):
        s = sub.dropna(subset=["auc_pure"])
        out[name] = {"n_pairs": len(sub),
                     "spearman_auc_overlap": float(spearmanr(sub.overlap, sub.auc)[0]),
                     "spearman_auc_pure_overlap": float(spearmanr(s.overlap, s.auc_pure)[0]),
                     "spearman_delta_overlap": float(spearmanr(s.overlap, s.delta)[0])}
    return out


# ── Per model ────────────────────────────────────────────────────────────────
res, tabs = {}, {}
for model in ("main", "sham"):
    print(model, flush=True)
    H, S, F = arrays(load(model))
    t = pair_rows(H, S, F)
    t.insert(0, "model", model)
    tabs[model], res[model] = t, links(t)
    print("  ", res[model], flush=True)
pd.concat(tabs.values()).to_csv(f"{SP}/pairwise_overlap.csv", index=False, float_format="%.4f")
json.dump(res, open(f"{SP}/pairwise_overlap.json", "w"), indent=1)

# ── Figure: AUC against overlap ──────────────────────────────────────────────
t, r = tabs["main"], res["main"]["all"]
x = np.linspace(0, t.overlap.max(), 50)
fit = np.polyfit(t.overlap, t.auc, 1)
fig, a = plt.subplots(figsize=(9, 5.6), layout="constrained")
a.scatter(t.overlap, t.auc, s=36, color="#0072B2", edgecolors="white", lw=0.8, zorder=3)
a.plot(x, np.polyval(fit, x), color="#0072B2", lw=2, label=f"linear fit (Spearman {r['spearman_auc_overlap']:+.2f})")
# name the pairs furthest from the line: better (above) or worse (below) separated than their overlap predicts
resid = t.auc - np.polyval(fit, t.overlap)
for k in resid.abs().nlargest(6).index:
    q, up = t.loc[k], resid[k] > 0
    a.annotate(q.pair, (q.overlap, q.auc), xytext=(0, 8 if up else -8), textcoords="offset points",
               fontsize=9, color="#333333", ha="center", va="bottom" if up else "top")
a.axhline(0.5, color="#888888", lw=0.8, ls=":")
a.set_xlabel("label overlap: share of the pair's images whose label has both habitats")
a.set_ylabel("pairwise AUC")
a.set_title("One point per pair of habitats (main model)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9.5, loc="upper right")
a.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{SP}/pairwise_overlap.png", dpi=130)
plt.close(fig)
print("wrote pairwise_overlap.csv, pairwise_overlap.json, pairwise_overlap.png")

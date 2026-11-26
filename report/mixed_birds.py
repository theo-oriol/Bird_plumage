import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from svlib import SP, NAMES, NH, EPS, MIN_SIDE, load, arrays, family_auc, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Do birds that use several habitats only add noise? Main model, clean images.
#   1. Per pair (as in pairwise_overlap.py): pairwise AUC on mixed birds only, those whose label has
#      both A and B, main habitat A against main habitat B. Noise -> 0.5; the model reads which of the
#      two dominates -> above 0.5. Compared with the AUC on pure birds (A without B vs. B without A).
#   2. Per habitat, among the birds that use it: rank correlation between the label share and the
#      model's output for the habitat. Does the output follow how much a bird uses the habitat?
MODEL = "main"
MIN_IMG, MIN_FAM = 200, 5  # as in pairwise_check.py
SHORT = {0: "Forest", 1: "Savanna", 2: "Shrubland", 3: "Grassland", 4: "Desert", 5: "Marine Int.",
         6: "Artificial", 7: "Neritic", 8: "Wetlands", 9: "Rocky"}

H, S, F = arrays(load(MODEL))
fam2i, fidx, wauc = family_auc(F)
main_h, L = H.argmax(1), np.log(S + EPS)
ok = [h for h in range(NH) if (main_h == h).sum() >= MIN_IMG and len(set(F[main_h == h])) >= MIN_FAM]


def tested(sel, y):
    return min(y.sum(), (~y).sum()) >= MIN_SIDE and min(len(set(F[sel][y])), len(set(F[sel][~y]))) >= MIN_FAM


# ── 1. Mixed vs. pure birds, per pair ────────────────────────────────────────
rows = []
for i, a in enumerate(ok):
    for b in ok[i + 1:]:
        m = (main_h == a) | (main_h == b)
        both = (H[:, a] > 0) & (H[:, b] > 0)
        rec = {"a": NAMES[a], "b": NAMES[b], "pair": f"{SHORT[a]}–{SHORT[b]}"}
        res = {}
        for name, sel in (("mixed", m & both), ("pure", m & ~both)):
            y = main_h[sel] == a
            if tested(sel, y):
                res[name] = wauc(L[sel, a] - L[sel, b], y, fidx[sel])
                rec.update({f"auc_{name}": res[name][0], f"{name}_lo": ci(res[name][1])[0], f"{name}_hi": ci(res[name][1])[1]})
            rec[f"n_{name}"] = int(sel.sum())
        if len(res) == 2:
            d = res["pure"][1] - res["mixed"][1]
            rec.update({"pure_minus_mixed": res["pure"][0] - res["mixed"][0], "diff_lo": ci(d)[0], "diff_hi": ci(d)[1]})
        rows.append(rec)
        print(rec["pair"], {k: round(v, 3) for k, v in rec.items() if k.startswith(("auc", "pure_minus"))}, flush=True)
pairs = pd.DataFrame(rows)

# ── 2. Does the output follow the share, among users? ────────────────────────
track = []
for h in range(NH):
    u = H[:, h] > 0
    if u.sum() < MIN_SIDE:
        continue
    rho = spearmanr(H[u, h], S[u, h])[0]
    # family bootstrap: families resampled with replacement, 200 resamples
    rng = np.random.default_rng(h)
    members = pd.Series(np.flatnonzero(u)).groupby(fidx[u]).apply(np.array)
    bt = []
    for _ in range(200):
        pick = rng.choice(len(members), len(members))
        idx = np.concatenate(members.iloc[pick].to_list())
        bt.append(spearmanr(H[idx, h], S[idx, h])[0])
    track.append({"habitat": NAMES[h], "n_users": int(u.sum()), "spearman": rho, "lo": ci(np.array(bt))[0], "hi": ci(np.array(bt))[1]})
    print(f"{NAMES[h][:24]:24s} share vs. output among users: rho {rho:.3f} [{track[-1]['lo']:.3f}, {track[-1]['hi']:.3f}]", flush=True)
track = pd.DataFrame(track)

# ── Summary and write ────────────────────────────────────────────────────────
both_ok = pairs.dropna(subset=["auc_mixed", "auc_pure"])
summ = {"n_pairs_mixed_tested": int(pairs.auc_mixed.notna().sum()),
        "mixed_above_chance": int((pairs.mixed_lo > 0.5).sum()), "mixed_median": float(pairs.auc_mixed.median()),
        "pure_median_same_pairs": float(both_ok.auc_pure.median()), "mixed_median_same_pairs": float(both_ok.auc_mixed.median()),
        "pure_better": int((both_ok.diff_lo > 0).sum()), "mixed_better": int((both_ok.diff_hi < 0).sum()),
        "n_pairs_both": int(len(both_ok))}
print(json.dumps(summ, indent=1))
pairs.to_csv(f"{SP}/mixed_birds_pairs.csv", index=False, float_format="%.4f")
track.to_csv(f"{SP}/mixed_birds_track.csv", index=False, float_format="%.4f")
json.dump({"model": MODEL, "summary": summ}, open(f"{SP}/mixed_birds.json", "w"), indent=1)
print("wrote mixed_birds_{pairs,track}.csv, mixed_birds.json")

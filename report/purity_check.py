import json

import numpy as np
import pandas as pd

from svlib import SP, B, GN, GROUPS, MIN_SIDE, load, arrays, family_auc, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Is Sea easy only because its birds are pure (all of their label in Sea)? Main model, clean images,
# one-vs-rest group AUC (bird in its main group vs. all others), positives split by how much of their
# label lies in the group. Standardized AUC: the per-bin AUCs averaged with the same bin weights for
# every group (the pooled share distribution of all positives), i.e. every group given the same purity.
MODEL = "main"
BINS = [(0.999, 1.01, "pure (100%)"), (0.75, 0.999, "75-99%"), (0.5, 0.75, "50-74%"), (0.0, 0.5, "<50%")]

# ── Load ─────────────────────────────────────────────────────────────────────
H, S, F = arrays(load(MODEL))
H = H / H.sum(1, keepdims=True)
_, fidx, wauc = family_auc(F)
gshare = np.stack([H[:, GROUPS[g]].sum(1) for g in GN], 1)
gs = gshare.argmax(1)
binof = np.full(len(H), -1)
for b, (lo, hi, _) in enumerate(BINS):
    binof[(gshare.max(1) >= lo) & (gshare.max(1) < hi)] = b
assert (binof >= 0).all()


def auc_subset(g, pos):
    # positives = main-group birds selected by `pos`, negatives = every bird of another main group
    m = pos | (gs != g)
    y = (gs == g)[m]
    if y.sum() < MIN_SIDE:
        return np.nan, np.full(B, np.nan)
    return wauc(S[m][:, GROUPS[GN[g]]].sum(1), y, fidx[m])


# ── Per group ────────────────────────────────────────────────────────────────
# pooled bin weights over all positives (every image is a positive of its main group)
wpool = np.bincount(binof, minlength=len(BINS)) / len(binof)
rows, std = [], {}
for g, name in enumerate(GN):
    ing = gs == g
    allr = auc_subset(g, ing)
    bins = [auc_subset(g, ing & (binof == b)) for b in range(len(BINS))]
    mixed = auc_subset(g, ing & (binof > 0))
    nb = np.array([(ing & (binof == b)).sum() for b in range(len(BINS))])
    P = np.array([x[0] for x in bins])
    BT = np.stack([x[1] for x in bins])
    ok = ~np.isnan(P)
    w = wpool[ok] / wpool[ok].sum()
    sp, sb = (w * P[ok]).sum(), (w[:, None] * BT[ok]).sum(0)
    std[name] = (sp, sb)
    r = {"group": name, "n_pos": int(ing.sum()), "share_pure": float(nb[0] / nb.sum()),
         "mean_share": float(gshare[ing, g].mean()), "auc_all": allr[0], "auc_all_ci": ci(allr[1]).tolist(),
         "auc_mixed": mixed[0], "auc_mixed_ci": ci(mixed[1]).tolist(), "auc_std": float(sp), "auc_std_ci": ci(sb).tolist(),
         "std_bins_used": int(ok.sum())}
    for b, (_, _, lab) in enumerate(BINS):
        r[f"n_{lab}"] = int(nb[b])
        r[f"auc_{lab}"] = P[b]
        r[f"auc_{lab}_ci"] = ci(BT[b]).tolist() if ok[b] else [np.nan, np.nan]
    rows.append(r)
    print(f"{name:26s} pure {r['share_pure']:.2f}  all {allr[0]:.3f}  mixed {mixed[0]:.3f}  std {sp:.3f}  "
          + "  ".join(f"{lab} {P[b]:.3f} (n={nb[b]})" for b, (_, _, lab) in enumerate(BINS)))

# ── Sea vs. each other group, at equal purity ────────────────────────────────
sea = GN.index("Sea")
diffs = {}
for name in GN:
    if name == "Sea":
        continue
    D = std["Sea"][1] - std[name][1]
    diffs[name] = {"delta": float(std["Sea"][0] - std[name][0]), "ci": ci(D).tolist()}
    print(f"Sea - {name}: {diffs[name]['delta']:+.3f} [{diffs[name]['ci'][0]:+.3f}, {diffs[name]['ci'][1]:+.3f}]")

pd.DataFrame([{k: (v if not isinstance(v, list) else f"{v[0]:.4f};{v[1]:.4f}") for k, v in r.items()} for r in rows]) \
    .to_csv(f"{SP}/purity_check.csv", index=False)
json.dump({"model": MODEL, "B": B, "bins": [b[2] for b in BINS], "pooled_bin_weights": wpool.tolist(),
           "groups": rows, "sea_minus_group_std": diffs},
          open(f"{SP}/purity_check.json", "w"), indent=1, default=float)

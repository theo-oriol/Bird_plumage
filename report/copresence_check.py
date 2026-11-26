import json
import os

import numpy as np

from svlib import SP, B, NH, NAMES, MIN_SIDE, EPS, load, arrays, family_auc, ci

MIN_FAM = 5

# ── Per model ────────────────────────────────────────────────────────────────
# Among birds that use A: does the B output find those that also use B? Birds using A and B use less of
# A, so they may only look less typical of A. Two controls: 1 - A output (atypicality alone, knows
# nothing about B) and B / (1 - A) (B's share of the output left over by A: does the model put that
# leftover on B rather than anywhere else?). Paired bootstrap of B minus atypicality.
out = {"habitat_names": NAMES, "B": B, "min_side": MIN_SIDE, "min_fam": MIN_FAM}
for model in os.environ.get("MODELS", "main,sham").split(","):
    H, S, F = arrays(load(model))
    _, fidx, wauc = family_auc(F)
    pairs = {}
    for a in range(NH):
        m = H[:, a] > 0
        fi = fidx[m]
        for b in range(NH):
            if a == b:
                continue
            y = H[m, b] > 0
            rec = {"n": int(m.sum()), "n_fam": int(len(set(fi))), "n_with_b": int(y.sum()), "n_without_b": int((~y).sum()),
                   "n_fam_with_b": int(len(set(fi[y]))), "n_fam_without_b": int(len(set(fi[~y])))}
            if min(y.sum(), (~y).sum()) >= MIN_SIDE and min(rec["n_fam_with_b"], rec["n_fam_without_b"]) >= MIN_FAM:
                auc, boots = wauc(S[m, b], y, fi)
                lo, hi = ci(boots)
                rec.update(auc=float(auc), lo=float(lo), hi=float(hi))
                atyp, bt_atyp = wauc(1 - S[m, a], y, fi)
                ratio, bt_ratio = wauc(S[m, b] / np.maximum(1 - S[m, a], EPS), y, fi)
                rec.update(auc_atyp=float(atyp), lo_atyp=float(ci(bt_atyp)[0]), hi_atyp=float(ci(bt_atyp)[1]),
                           auc_ratio=float(ratio), lo_ratio=float(ci(bt_ratio)[0]), hi_ratio=float(ci(bt_ratio)[1]),
                           b_minus_atyp=float(auc - atyp), b_minus_atyp_lo=float(ci(boots - bt_atyp)[0]),
                           b_minus_atyp_hi=float(ci(boots - bt_atyp)[1]))
                print(f"  {model} uses {NAMES[a][:20]:20s} -> also {NAMES[b][:20]:20s} AUC {auc:.3f} [{lo:.3f}, {hi:.3f}], 1-A {atyp:.3f}, B/(1-A) {ratio:.3f}", flush=True)
            pairs[f"{a},{b}"] = rec
    out[model] = pairs

# ── Write ────────────────────────────────────────────────────────────────────
json.dump(out, open(f"{SP}/copresence_check.json", "w"))
print("wrote copresence_check.json")

import json

import numpy as np
import pandas as pd

from svlib import SP, B, TERTS, SEXES, DIMORPHISM_CSV, load, arrays, family_auc, group_ovr, species_with_both_sexes, \
    dimorphism_tertiles, compare, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Robustness of the dimorphism result (section 8) to the index: the index divides the male-female distance by the
# within-sex distances, which are unstable when a sex has only 2 images. Same analysis as
# sex_groups.py (female - male group AUC per tertile, main model), with the tertiles recomputed on the
# species that have at least MIN_PER_SEX images of each sex in both views; and the most extreme species.
MODEL = "main"
MIN_PER_SEX = 3

# ── Species kept ─────────────────────────────────────────────────────────────
counts = pd.concat([pd.read_csv(DIMORPHISM_CSV.format(v)).set_index("species")[["n_male", "n_female"]].min(1).rename(v)
                    for v in ("back", "belly")], axis=1)
enough = set(counts.index[(counts >= MIN_PER_SEX).all(1)])

d = load(MODEL)
fam2i, _, wauc = family_auc(d.family)
both = species_with_both_sexes(d.species, d.sex)
out = {"model": MODEL, "B": B, "min_per_sex": MIN_PER_SEX}
for name, keep in (("all", both), ("robust", both & enough)):
    tert, q, dim = dimorphism_tertiles(keep)
    dd = d[d.species.isin(tert.index)].copy()
    dd["tert"] = dd.species.map(tert)
    res = {}
    for t in TERTS:
        for sx in SEXES:
            sub = dd[(dd.tert == t) & (dd.sex == sx)]
            H, S, F = arrays(sub)
            res[f"{t}_{sx}"] = group_ovr(H, S, np.array([fam2i[x] for x in F], np.int32), wauc)
    diffs = {t: compare(res[f"{t}_F"], res[f"{t}_M"]) for t in TERTS}
    gap = {t: np.nanmean(res[f"{t}_F"][1] - res[f"{t}_M"][1], 0) for t in ("low", "high")}
    out[name] = {"n_species": int(len(tert)), "cuts": q.tolist(),
                 "gap": {t: {"mean": diffs[t]["mean"], "mean_ci": diffs[t]["mean_ci"]} for t in TERTS},
                 "trend": {"mean": diffs["high"]["mean"] - diffs["low"]["mean"], "ci": ci(gap["high"] - gap["low"]).tolist()}}
    print(name, out[name], flush=True)

# ── The most extreme species ─────────────────────────────────────────────────
tert, q, dim = dimorphism_tertiles(both)
top = dim.sort_values("index", ascending=False).head(15)
out["top_species"] = [{"species": s, "index": float(r["index"]), "min_images_per_sex": int(counts.loc[s].min())}
                      for s, r in top.iterrows()]
high = tert.index[tert == "high"]
out["high_tertile_low_n_share"] = float((counts.loc[high].min(1) < MIN_PER_SEX).mean())
print(json.dumps(out["top_species"][:10]), out["high_tertile_low_n_share"])

json.dump(out, open(f"{SP}/dimorph_robust.json", "w"), indent=1)
print("wrote dimorph_robust.json")

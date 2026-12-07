import sys
import json

import numpy as np
import pandas as pd
import torch

from paths import PROJECT_ROOT
from svlib import BASE, SP, NAMES, NH, EPS, MIN_SIDE, family_auc, ci

sys.path.insert(0, PROJECT_ROOT)
from src.model.heads import Heads  # noqa: E402

# ── Settings ─────────────────────────────────────────────────────────────────
# What the model does with its 16 crops, on the images of the 3 folds (main model, evaluation crops;
# per-crop data from scripts/extract_features.py). A crop's "vote" = the model's output for a bag made of that
# crop alone (the heads applied to its feature), so the bag output is the heads applied to the
# attention-weighted mean of the votes' inputs.
#   1. How much attention each crop size gets (clean images)
#   2. Does the attention pick the informative crops? (AUC of single crops and of other poolings),
#      on clean images and under the ablations of COND (cond_<name>.npz, scripts/extract_features.py --conditions)
#   2b. The 15 least attended crops pooled together against the most attended crop alone (clean images only: the
#       ablation files have no crop features)
#   3. When a bird uses a second habitat, does the signal need the attention? (clean images)
MODEL = "main"
FOLDS = (0, 1, 2)
COND = {"A1": "All colour removed (A1)", "A7": "All light/dark removed, colour kept (A7)",
        "A2": "Greyscale, standardized lightness (A2)", "A5": "Fine/coarse detail balance regraded (A5)",
        "A4_theta0_L41": "Directional blur, 0°, length 41 (A4)", "A3_h16_r1": "Structure above 16 px lost (A3 h16, shuffle 1)",
        "A3_h1_r1": "Pixels shuffled (A3 h1, shuffle 1)"}
SIZES = (128, 224)
MIN_FAM = 5  # as in copresence_check.py
SHORT = {0: "Forest", 1: "Savanna", 2: "Shrubland", 3: "Grassland", 4: "Desert", 5: "Marine Int.",
         6: "Artificial", 7: "Neritic", 8: "Wetlands", 9: "Rocky"}


# ── Load the crops, with each crop's vote ────────────────────────────────────
def load_fold(k):
    d = np.load(f"{BASE}/{MODEL}_fold{k}/eval/features/eval.npz")
    heads = Heads(d["crop_features"].shape[-1], NH, dropout=0.0)
    heads.load_state_dict(torch.load(f"{BASE}/{MODEL}_fold{k}/checkpoints/best.pt", map_location="cpu", weights_only=False)["heads"])
    heads.eval()
    Xc = torch.from_numpy(d["crop_features"].astype(np.float32))
    with torch.no_grad():
        votes = torch.softmax(heads.reg_head(Xc), -1).numpy()
        bag_check = torch.softmax(heads.reg_head(torch.from_numpy(d["bag_feature"])), -1).numpy()
        uniform = torch.softmax(heads.reg_head(Xc.mean(1)), -1).numpy()
        # the 15 crops other than the most attended one: mean feature, and their attention renormalized
        att = torch.from_numpy(d["attention"].astype(np.float32))
        w = att.scatter(1, att.argmax(1, keepdim=True), 0.0)
        rest_eq = torch.softmax(heads.reg_head((Xc * (w > 0)[..., None]).sum(1) / 15), -1).numpy()
        rest_att = torch.softmax(heads.reg_head((Xc * (w / w.sum(1, keepdim=True))[..., None]).sum(1)), -1).numpy()
    assert np.abs(bag_check - d["reg_prob"]).max() < 1e-3, "heads do not reproduce the saved outputs"
    r = {k2: d[k2] for k2 in ("stem", "family", "habitat", "reg_prob", "attention", "boxes")}
    r.update(votes=votes, uniform=uniform, rest_eq=rest_eq, rest_att=rest_att, fold=np.full(len(d["stem"]), k))
    return sort_crops(r)


def sort_crops(r):
    # crops sorted by size, then left to right: columns 0-7 = 128 px, 8-15 = 224 px
    order = np.lexsort((r["boxes"][:, :, 2], r["boxes"][:, :, 0]), axis=1)
    for key in ("attention", "boxes", "votes"):
        r[key] = np.take_along_axis(r[key], order.reshape(order.shape + (1,) * (r[key].ndim - 2)), 1)
    assert (r["boxes"][:, :8, 0] == SIZES[0]).all() and (r["boxes"][:, 8:, 0] == SIZES[1]).all()
    return r


def load_cond(k, cond, stems):
    # the same images under one ablation (votes and equal-weight output saved by the extractor)
    path = f"{BASE}/{MODEL}_fold{k}/eval/features/cond_{cond}.npz"
    try:
        d = np.load(path)
    except FileNotFoundError:
        return None
    assert (d["stem"] == stems).all(), f"{path}: images differ from eval.npz"
    r = {k2: d[k2] for k2 in ("reg_prob", "attention", "boxes", "uniform")}
    r["votes"] = d["votes"].astype(np.float32)
    return sort_crops(r)


parts = [load_fold(k) for k in FOLDS]
D = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
H, S, A, V = D["habitat"], D["reg_prob"].astype(np.float64), D["attention"], D["votes"].astype(np.float64)
n = len(H)
fam2i, fidx, wauc = family_auc(D["family"])
print(f"{n} images, {len(fam2i)} families", flush=True)


# ── 1. Attention by crop size ────────────────────────────────────────────────
# share of the attention on the 224 px crops, attention of the top crop and how often it is a 224 px one
def concentration(A):
    return {"top_crop_attention_mean": float(A.max(1).mean()), "uniform": 1 / 16,
            "share_224": float(A[:, 8:].sum(1).mean()), "top_crop_is_224": float((A.argmax(1) >= 8).mean()),
            "top_crop_attention_quartiles": np.percentile(A.max(1), [25, 50, 75]).tolist()}


top = concentration(A)
print(top, flush=True)

# ── 2. Does the attention pick the informative crops? ────────────────────────
# per-habitat AUC (positive = the bird uses the habitat), macro over habitats, as in crop_sampling.py
ok_h = [h for h in range(NH) if min((H[:, h] > 0).sum(), (H[:, h] == 0).sum()) >= MIN_SIDE]


def scorers(S, A, V, U):
    pick = lambda idx: V[np.arange(n), idx]  # noqa: E731
    return {"bag (trained attention)": S,
            "same crops, equal weights": U,
            "highest-attention crop alone": pick(A.argmax(1)),
            "lowest-attention crop alone": pick(A.argmin(1)),
            "one 128 px crop alone (mean of the 8)": [V[:, c] for c in range(8)],
            "one 224 px crop alone (mean of the 8)": [V[:, c] for c in range(8, 16)]}


def macro(sc):
    # macro AUC and its bootstrap; a list of scores = the mean of their AUCs
    sc = sc if isinstance(sc, list) else [sc]
    res = [[wauc(s[:, h], H[:, h] > 0, fidx) for h in ok_h] for s in sc]
    return (np.mean([[p for p, _ in r] for r in res]),
            np.mean([np.mean([bt for _, bt in r], 0) for r in res], 0))


def pooling_rows(condition, sc):
    # every scorer, its change vs. the bag (paired), and the gap most - least attended crop
    auc = {name: macro(x) for name, x in sc.items()}
    p0, bt0 = auc["bag (trained attention)"]
    rows = [{"condition": condition, "scorer": name, "macro_auc": p, "lo": ci(bt)[0], "hi": ci(bt)[1],
             "delta": p - p0, "delta_lo": ci(bt - bt0)[0], "delta_hi": ci(bt - bt0)[1]} for name, (p, bt) in auc.items()]
    (pt, btt), (pl, btl) = auc["highest-attention crop alone"], auc["lowest-attention crop alone"]
    rows.append({"condition": condition, "scorer": "highest minus lowest-attention crop", "macro_auc": pt - pl,
                 "lo": ci(btt - btl)[0], "hi": ci(btt - btl)[1]})
    return rows


rows = pooling_rows("clean", scorers(S, A, V, D["uniform"].astype(np.float64)))
conc = {"clean": top}
for cond, label in COND.items():
    cp = [load_cond(k, cond, p["stem"]) for k, p in zip(FOLDS, parts)]
    if any(c is None for c in cp):
        print(f"{cond}: no cond_{cond}.npz for every fold, skipped (scripts/extract_features.py --conditions)", flush=True)
        continue
    C = {key: np.concatenate([c[key] for c in cp]) for key in cp[0]}
    rows += pooling_rows(label, scorers(C["reg_prob"].astype(np.float64), C["attention"], C["votes"].astype(np.float64),
                                        C["uniform"].astype(np.float64)))
    conc[label] = concentration(C["attention"])
    print(f"{label}: done", flush=True)
pooling = pd.DataFrame(rows)

# ── 2b. The 15 least attended crops against the most attended one ────────────
# paired on the same images (clean): each pooling of the 15 against the top crop alone and against the bag
auc_top, auc_bag = macro(V[np.arange(n), A.argmax(1)]), macro(S)
rest15 = {}
for name in ("rest_eq", "rest_att"):
    p, bt = macro(D[name].astype(np.float64))
    rest15[name] = {"macro_auc": p, "ci": ci(bt).tolist(), "minus_top": p - auc_top[0], "minus_top_ci": ci(bt - auc_top[1]).tolist(),
                    "minus_bag": p - auc_bag[0], "minus_bag_ci": ci(bt - auc_bag[1]).tolist()}
print(json.dumps(rest15, indent=1, default=float), flush=True)
print(pooling.to_string(index=False, float_format="%.3f"), flush=True)

# ── 3. Second habitat: does the signal need the attention? ───────────────────
# cells as in copresence_check.py: among birds that use A, those that also use B against those that
# do not. Score = the bag output for B, or the plain mean of the crops' log votes for B (no attention)
log_v = np.log(V + EPS)
cells = []
for a in range(NH):
    m = H[:, a] > 0
    fi = fidx[m]
    for b in range(NH):
        if a == b:
            continue
        y = H[m, b] > 0
        if min(y.sum(), (~y).sum()) < MIN_SIDE or min(len(set(fi[y])), len(set(fi[~y]))) < MIN_FAM:
            continue
        lb = log_v[m, :, b]
        rec = {"a": NAMES[a], "b": NAMES[b], "cell": f"{SHORT[a]} → {SHORT[b]}", "n_with_b": int(y.sum()), "n_without_b": int((~y).sum())}
        for name, sc in (("bag", np.log(S[m, b] + EPS)), ("crop_mean", lb.mean(1))):
            p, bt = wauc(sc, y, fi)
            rec.update({f"auc_{name}": p, f"auc_{name}_lo": ci(bt)[0], f"auc_{name}_hi": ci(bt)[1]})
        cells.append(rec)
cells = pd.DataFrame(cells)


def tally(col):
    # median over the cells
    return {"median": float(cells[col].median()), "n_cells": len(cells)}


second = {c: tally(c) for c in ("auc_bag", "auc_crop_mean")}
print(json.dumps(second, indent=1), flush=True)

# ── Write ────────────────────────────────────────────────────────────────────
pooling.to_csv(f"{SP}/crop_attention_pooling.csv", index=False, float_format="%.4f")
cells.to_csv(f"{SP}/crop_attention_second.csv", index=False, float_format="%.4f")
json.dump({"model": MODEL, "n_images": n, "n_families": len(fam2i), "habitats_in_macro": [NAMES[h] for h in ok_h],
           "attention": conc, "rest15": rest15, "second_habitat": second}, open(f"{SP}/crop_attention.json", "w"), indent=1)

print("wrote crop_attention.json, crop_attention_{pooling,second}.csv")

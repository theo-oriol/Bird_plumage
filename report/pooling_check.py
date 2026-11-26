import sys
import json

import numpy as np
import pandas as pd
import torch

from paths import PROJECT_ROOT
from svlib import BASE, SP, NAMES, NH, MIN_SIDE, family_auc, ci

sys.path.insert(0, PROJECT_ROOT)
from src.model.heads import Heads  # noqa: E402

# ── Settings ─────────────────────────────────────────────────────────────────
# Why do equal weights do as well as the trained attention (6.3)? Two explanations:
#   a. a few crops have much larger features than the others, so the plain mean is already dominated
#      by them, i.e. implicitly weighted like the attention;
#   b. the 16 crops of an image give similar features, so any weighting gives about the same mean.
# Tests on clean images (main model, 3 folds, per-crop features from extract_features.py): feature
# norms and their link with the attention; the mean with every crop rescaled to the same norm; how
# similar the crops are; and the bag with deliberately wrong weights (shuffled, inverted, one crop).
MODEL = "main"
FOLDS = (0, 1, 2)
SEED = 0


# ── Per fold: features, heads, every pooling ─────────────────────────────────
def rank_rows(x):
    return x.argsort(1).argsort(1).astype(np.float64)


def fold_scores(k, rng):
    d = np.load(f"{BASE}/{MODEL}_fold{k}/eval/features/eval.npz")
    heads = Heads(d["crop_features"].shape[-1], NH, dropout=0.0)
    heads.load_state_dict(torch.load(f"{BASE}/{MODEL}_fold{k}/checkpoints/best.pt", map_location="cpu", weights_only=False)["heads"])
    heads.eval()
    X = d["crop_features"].astype(np.float32)  # [n, 16, d]
    A = d["attention"].astype(np.float32)
    n = len(X)
    norm = np.linalg.norm(X, axis=2)  # [n, 16]

    # weights: trained, equal, shuffled among the crops of the image, inverted, the top crop only
    perm = rng.permuted(np.tile(np.arange(16), (n, 1)), axis=1)
    inv = 1 / A
    W = {"bag (trained attention)": A,
         "equal weights": np.full_like(A, 1 / 16),
         "attention shuffled among the 16 crops": np.take_along_axis(A, perm, 1),
         "attention inverted (least attended weighs most)": inv / inv.sum(1, keepdims=True)}
    pooled = {name: np.einsum("bn,bnd->bd", w, X) for name, w in W.items()}
    # every crop rescaled to the image's mean norm before the plain mean: no crop dominates by its size
    Xn = X / norm[:, :, None] * norm.mean(1, keepdims=True)[:, :, None]
    pooled["equal weights, every crop rescaled to the same norm"] = Xn.mean(1)

    with torch.no_grad():
        out = {name: torch.softmax(heads.reg_head(torch.from_numpy(p)), -1).numpy() for name, p in pooled.items()}
        votes = torch.softmax(heads.reg_head(torch.from_numpy(X)), -1).numpy()
    assert np.abs(out["bag (trained attention)"] - d["reg_prob"]).max() < 1e-3, "heads do not reproduce the saved outputs"
    out["mean of the 16 crops' votes (output space)"] = votes.mean(1)

    # ── Descriptives ──
    rn, ra = rank_rows(norm), rank_rows(A)
    rn -= rn.mean(1, keepdims=True)
    ra -= ra.mean(1, keepdims=True)
    rho = (rn * ra).sum(1) / np.sqrt((rn ** 2).sum(1) * (ra ** 2).sum(1))  # within-image Spearman
    U = X / norm[:, :, None]
    cos = np.einsum("bid,bjd->bij", U, U)[:, ~np.eye(16, dtype=bool)].mean(1)  # mean pairwise cosine
    m_eq, m_att = pooled["equal weights"], pooled["bag (trained attention)"]
    cos_pool = (m_eq * m_att).sum(1) / np.linalg.norm(m_eq, axis=1) / np.linalg.norm(m_att, axis=1)
    # spread between crops relative to the shared part: |crop - image mean| / |image mean|
    spread = np.linalg.norm(X - m_eq[:, None], axis=2).mean(1) / np.linalg.norm(m_eq, axis=1)
    desc = {"norm_cv": norm.std(1) / norm.mean(1), "norm_max_over_median": norm.max(1) / np.median(norm, 1),
            "norm_attention_spearman": rho, "crop_cosine": cos, "pooled_cosine_bag_equal": cos_pool,
            "crop_spread_over_mean": spread, "top_attention": A.max(1)}
    return d["habitat"], d["family"], out, desc


rng = np.random.default_rng(SEED)
parts = [fold_scores(k, rng) for k in FOLDS]
H = np.concatenate([p[0] for p in parts])
F = np.concatenate([p[1] for p in parts])
OUT = {name: np.concatenate([p[2][name] for p in parts]).astype(np.float64) for name in parts[0][2]}
DESC = {name: np.concatenate([p[3][name] for p in parts]) for name in parts[0][3]}
fam2i, fidx, wauc = family_auc(F)
print(f"{len(H)} images, {len(fam2i)} families", flush=True)

# ── AUC of every pooling, paired with the bag ────────────────────────────────
ok_h = [h for h in range(NH) if min((H[:, h] > 0).sum(), (H[:, h] == 0).sum()) >= MIN_SIDE]


def macro(s):
    res = [wauc(s[:, h], H[:, h] > 0, fidx) for h in ok_h]
    return np.mean([p for p, _ in res]), np.mean([bt for _, bt in res], 0)


auc = {name: macro(s) for name, s in OUT.items()}
p0, bt0 = auc["bag (trained attention)"]
rows = [{"pooling": name, "macro_auc": p, "lo": ci(bt)[0], "hi": ci(bt)[1], "delta": p - p0,
         "delta_lo": ci(bt - bt0)[0], "delta_hi": ci(bt - bt0)[1]} for name, (p, bt) in auc.items()]
pool = pd.DataFrame(rows)
print(pool.to_string(index=False, float_format="%.4f"), flush=True)

# ── Descriptives: median and quartiles over images ───────────────────────────
desc = {name: {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}
        for name, v in DESC.items()}
print(json.dumps(desc, indent=1), flush=True)

# ── Write ────────────────────────────────────────────────────────────────────
pool.to_csv(f"{SP}/pooling_check.csv", index=False, float_format="%.4f")
json.dump({"model": MODEL, "n_images": int(len(H)), "habitats_in_macro": [NAMES[h] for h in ok_h], "descriptives": desc},
          open(f"{SP}/pooling_check.json", "w"), indent=1)
print("wrote pooling_check.{csv,json}")

import numpy as np
import pandas as pd

from svlib import BASE, SP, VIEWS, bootstrap_counts, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Where the attention goes on the body, per crop size: along the body (head -> tail) and in height
# (top -> bottom of the image); clean images of the 3 folds (main model, evaluation crops; attention
# and boxes from scripts/extract_features.py). Images have the head on the left and the tail on the right.
MODEL = "main"
N_BINS = 5  # each axis split into 5 equal parts
SIZES = (128, 224)

# ── Crop positions ───────────────────────────────────────────────────────────
npz = [np.load(f"{BASE}/{MODEL}_fold{k}/eval/features/eval.npz") for k in range(3)]
d = pd.DataFrame({"stem": np.concatenate([z["stem"] for z in npz]), "family": np.concatenate([z["family"] for z in npz])})
A, M = (np.concatenate([z[key] for z in npz]) for key in ("attention", "boxes"))  # boxes: (size, y, x)
size, cy, cx = M[:, :, 0], M[:, :, 1] + M[:, :, 0] / 2, M[:, :, 2] + M[:, :, 0] / 2


def to_bins(c):
    # crop centre between the extreme crop centres of that image (both sizes): 0 = head end / top,
    # 1 = tail end / bottom, cut into N_BINS parts
    lo, hi = c.min(1, keepdims=True), c.max(1, keepdims=True)
    return np.minimum(((c - lo) / np.maximum(hi - lo, 1) * N_BINS).astype(int), N_BINS - 1)


crops = pd.DataFrame({"family": np.repeat(d.family.to_numpy(), cx.shape[1]),
                      "view": np.repeat(d.stem.str.split("_").str[4].to_numpy(), cx.shape[1]),
                      "size": size.ravel(), "body": to_bins(cx).ravel(), "height": to_bins(cy).ravel(), "att": A.ravel()})
fams = sorted(crops.family.unique())
crops["fidx"] = crops.family.map({f: i for i, f in enumerate(fams)})
counts = bootstrap_counts(fams).astype(np.float64)  # [B, families]

# ── Attention per position, relative to the mean of that crop size ───────────
# ratio = mean attention of the crops in that bin / mean attention of all crops of that size;
# CI from resampling whole families (sums and counts per family, reweighted)
rows = []
for axis, view in [(ax_, v) for ax_ in ("body", "height") for v in VIEWS + ("all",)]:
    sub = crops if view == "all" else crops[crops.view == view]
    for s in SIZES:
        c = sub[sub["size"] == s].rename(columns={axis: "bin"})
        tab = c.groupby(["fidx", "bin"]).att.agg(["sum", "count"]).unstack(fill_value=0).reindex(range(len(fams)), fill_value=0)
        att_sum, n = tab["sum"].to_numpy(), tab["count"].to_numpy().astype(float)  # [families, bins]
        w_sum, w_n = counts @ att_sum, counts @ n                                  # [B, bins]
        ratio_b = (w_sum / w_n) / (w_sum.sum(1) / w_n.sum(1))[:, None]
        ratio = (att_sum.sum(0) / n.sum(0)) / (att_sum.sum() / n.sum())
        lo_b, hi_b = ci(ratio_b.T)
        for b in range(N_BINS):
            rows.append({"axis": axis, "view": view, "crop_size": s, "bin": b, "position": f"{b / N_BINS:.1f}-{(b + 1) / N_BINS:.1f}",
                         "att_ratio": ratio[b], "att_ratio_lo": lo_b[b], "att_ratio_hi": hi_b[b],
                         "share_of_crops": n.sum(0)[b] / n.sum()})
out = pd.DataFrame(rows)
out.to_csv(f"{SP}/attention_position.csv", index=False, float_format="%.4f")
print(out[out.view == "all"].to_string(index=False, float_format="%.3f"))
print(f"wrote {SP}/attention_position.csv")

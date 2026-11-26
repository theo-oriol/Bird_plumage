import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from svlib import BASE, SP, VIEWS, bootstrap_counts, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Where the attention goes on the body, per crop size: along the body (head -> tail) and in height
# (top -> bottom of the image); clean images of the 3 folds (main model, evaluation crops; attention
# and boxes from extract_features.py). Images have the head on the left and the tail on the right.
MODEL = "main"
N_BINS = 5  # each axis split into 5 equal parts
SIZES = (128, 224)
COLOR = {128: "#0072B2", 224: "#D55E00"}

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
out_body, out_height = out[out.axis == "body"], out[out.axis == "height"]

# ── Figure ───────────────────────────────────────────────────────────────────
# top: attention along the body (A), where the crops fall (B); bottom: the same in height (C, D),
# drawn vertically with the top of the image at the top
x = (np.arange(N_BINS) + 0.5) / N_BINS
VIEW_LS = (":", "--", "-.")
fig, ((a, b), (c, e)) = plt.subplots(2, 2, figsize=(11, 8.2), width_ratios=[1.6, 1], height_ratios=[1, 1.15],
                                     layout="constrained")
for s in SIZES:
    r = out_body[(out_body.view == "all") & (out_body.crop_size == s)]
    a.fill_between(x, r.att_ratio_lo, r.att_ratio_hi, color=COLOR[s], alpha=0.2, lw=0)
    a.plot(x, r.att_ratio, "o-", color=COLOR[s], lw=2, ms=6, label=f"{s} px crops")
    r = out_height[(out_height.view == "all") & (out_height.crop_size == s)]
    c.fill_betweenx(x, r.att_ratio_lo, r.att_ratio_hi, color=COLOR[s], alpha=0.2, lw=0)
    c.plot(r.att_ratio, x, "o-", color=COLOR[s], lw=2, ms=6)
    for v, ls in zip(VIEWS, VIEW_LS):
        rv = out_body[(out_body.view == v) & (out_body.crop_size == s)]
        a.plot(x, rv.att_ratio, ls=ls, color=COLOR[s], lw=0.9, alpha=0.7)
        rv = out_height[(out_height.view == v) & (out_height.crop_size == s)]
        c.plot(rv.att_ratio, x, ls=ls, color=COLOR[s], lw=0.9, alpha=0.7)
a.axhline(1, color="#888888", lw=0.8)
c.axvline(1, color="#888888", lw=0.8)
a.set_xticks([0, 0.5, 1], ["head", "middle", "tail"])
a.set_ylabel("attention / mean of that crop size")
a.set_title("A. Attention along the body (band: 95% CI over families)", fontsize=10, loc="left")
views = [plt.Line2D([], [], color="#666666", lw=0.9, ls=ls, label=v) for v, ls in zip(VIEWS, VIEW_LS)]
a.legend(handles=a.get_legend_handles_labels()[0] + views, frameon=False, fontsize=9, loc="upper center", ncol=2)
c.set_yticks([0, 0.5, 1], ["top", "middle", "bottom"])
c.set_ylim(1.02, -0.02)
c.set_xlabel("attention / mean of that crop size")
c.set_title("C. Attention in height, top to bottom of the image (band: 95% CI)", fontsize=10, loc="left")
c.set_xlim(*a.get_ylim())  # same scale as A
w = 0.38 / N_BINS
for k, s in enumerate(SIZES):
    r = out_body[(out_body.view == "all") & (out_body.crop_size == s)]
    b.bar(x + (k - 0.5) * w, r.share_of_crops, w, color=COLOR[s], label=f"{s} px")
    r = out_height[(out_height.view == "all") & (out_height.crop_size == s)]
    e.barh(x + (k - 0.5) * w, r.share_of_crops, w, color=COLOR[s])
b.set_xticks([0, 0.5, 1], ["head", "middle", "tail"])
b.set_ylabel("share of the crops of that size")
b.set_title("B. Where the crops fall along the body", fontsize=10, loc="left")
e.set_yticks([0, 0.5, 1], ["top", "middle", "bottom"])
e.set_ylim(1.02, -0.02)
e.set_xlabel("share of the crops of that size")
e.set_title("D. Where the crops fall in height", fontsize=10, loc="left")
for ax in (a, b, c, e):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{SP}/attention_position.png", dpi=130)
plt.close(fig)
print("wrote attention_position.csv, attention_position.png")

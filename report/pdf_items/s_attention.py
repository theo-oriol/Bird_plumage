import csv
import os

from common import RES, Svg, ACC, ACC2, MUTED, f2, f3, pct, val_ci, cell, table, tr, figure, load, ref
from figs import axes, legend

# ── Settings ─────────────────────────────────────────────────────────────────
# Section: where does the attention go, and does it matter? (attention_position.csv, crop_attention.json/_pooling.csv)
POS = list(csv.DictReader(open(os.path.join(RES, "attention_position.csv"))))
CA = load("crop_attention.json")
POOL = list(csv.DictReader(open(os.path.join(RES, "crop_attention_pooling.csv"))))
SIZE_COL = {"128": ACC, "224": ACC2}


def pos_rows(axis, view="all", size=None):
    return [r for r in POS if r["axis"] == axis and r["view"] == view and (size is None or r["crop_size"] == size)]


def position_plot():
    s = Svg(640, 210)
    legend(s, 50, 12, [("128 px crops", ACC, None), ("224 px crops", ACC2, None), ("one view (back, belly, side)", MUTED, "2,2")])
    for p, (axis, title, ticks) in enumerate((("body", "A. Along the body", ["head", "middle", "tail"]),
                                              ("height", "B. In height", ["top", "middle", "bottom"]))):
        x0 = 50 + p * 310
        X, Y = axes(s, x0, 40, 250, 130, 0, 1, 0.85, 1.2, xt=[], yt=[0.9, 1.0, 1.1, 1.2], title=title,
                    ylab="attention / mean of the size" if p == 0 else "")
        for t, xv in zip(ticks, (0, 0.5, 1)):
            s.text(X(xv), 183, t, "middle", MUTED, 8.5)
        s.line(X(0), Y(1), X(1), Y(1), MUTED, 0.8, "3,3")
        for size, col in SIZE_COL.items():
            for view in ("Back", "Belly", "Side"):
                r = pos_rows(axis, view, size)
                s.path([(X((int(q["bin"]) + 0.5) / 5), Y(float(q["att_ratio"]))) for q in r], col, 0.8, dash="2,2", opacity=0.7)
            r = pos_rows(axis, "all", size)
            pts = [(X((int(q["bin"]) + 0.5) / 5), Y(float(q["att_ratio"]))) for q in r]
            s.path(pts, col, 1.8)
            for (x, y), q in zip(pts, r):
                s.line(x, Y(float(q["att_ratio_lo"])), x, Y(float(q["att_ratio_hi"])), col, 1.2)
                s.circle(x, y, 3, col)
    return figure("f_attpos", str(s), "Attention by position of the crop, along the body (A, head to tail) and in height (B, top to "
                  "bottom of the area the crops cover), relative to the mean attention of crops of the same size (1 = average). "
                  "Main model, clean images; bars: 95% family-bootstrap interval; dashed: each view.")


def pool(cond, scorer):
    return next(r for r in POOL if r["condition"] == cond and r["scorer"] == scorer)


def pooling_table():
    conds = list(dict.fromkeys(r["condition"] for r in POOL))
    rows = []
    for c in conds:
        bag, eq, top = pool(c, "bag (trained attention)"), pool(c, "same crops, equal weights"), pool(c, "highest-attention crop alone")
        gap = pool(c, "highest minus lowest-attention crop")
        att = CA["attention"].get(c, {})
        fl = lambda r, k: float(r[k])  # noqa: E731
        rows.append(tr(c.replace("clean", "Clean images"),
                       [f"<td>{f3(fl(bag, 'macro_auc'))}</td>", cell(fl(eq, "delta"), fl(eq, "delta_lo"), fl(eq, "delta_hi"), sign=True),
                        cell(fl(top, "delta"), fl(top, "delta_lo"), fl(top, "delta_hi"), sign=True),
                        cell(fl(gap, "macro_auc"), fl(gap, "lo"), fl(gap, "hi"), sign=True),
                        f"<td>{pct(att.get('share_224', float('nan')))}</td>"]))
    return table("t_pool", "Macro habitat AUC of the bag, and what the attention adds (main model; differences paired on the same "
                 "images).", ["Images", "Bag", "Equal weights &minus; bag", "Most attended crop &minus; bag",
                              "Most &minus; least attended crop", "Attention on 224 px crops"], rows,
                 "Equal weights: the same 16 crop features averaged with weight 1/16. A crop alone: the heads applied to its "
                 "feature only. A3 rows: first shuffle only. Grey: the interval includes 0. An equal share of the attention "
                 "would give 50% to the eight 224 px crops.", "small")


def section():
    a = CA["attention"]["clean"]
    tail = pos_rows("body", "all", "128")[-1]
    head224 = pos_rows("body", "all", "224")[0]
    eq = pool("clean", "same crops, equal weights")
    top, low = pool("clean", "highest-attention crop alone"), pool("clean", "lowest-attention crop alone")
    eqs = [float(r["delta"]) for r in POOL if r["scorer"] == "same crops, equal weights"]
    sh = CA["second_habitat"]
    r15 = CA["rest15"]["rest_eq"]
    h1k = next((k for k in CA["attention"] if "(A3 h1," in k), None)
    h1 = CA["attention"][h1k] if h1k else None
    top1 = pool(h1k, "highest-attention crop alone") if h1k else None
    return f"""
<section class="sec" id="s7">
<h2><span class=n>7</span>Where does the model look, and does it matter?</h2>
<p class=lead>The model sees each image as a bag of 16 crops (8 of 128 px, 8 of 224 px) and combines them with attention
weights that sum to 1. This section asks where the attention goes and whether the weighting matters for the prediction.</p>
<p>The most attended crop of an image gets on average {pct(a['top_crop_attention_mean'], 1)} of the attention, twice an equal
share ({pct(a['uniform'], 2)}): no crop dominates. The eight 224 px crops take {pct(a['share_224'])} of it, and the most attended
crop is a large one in {pct(a['top_crop_is_224'])} of images; a large crop shows about three times more plumage.</p>
{position_plot()}
<p>Small crops look at the tail: in the last fifth of the body they get {f2(float(tail['att_ratio']))} times their average
attention, in all three views. Large crops lean slightly towards the head ({f2(float(head224['att_ratio']))} in the first fifth).
This is partly by construction: crops lie entirely inside the bird, so large crops rarely fit in the narrow tail
({pct(float(pos_rows('body', 'all', '224')[-1]['share_of_crops']))} of them fall in the last fifth, against
{pct(float(tail['share_of_crops']))} of the small ones). In height, the differences stay within a few percent. The attention is a
preference, not a spotlight ({ref('f_attpos')}).</p>
<h3>Does the weighting matter?</h3>
<p>The attention does rank the crops: alone, the most attended crop gives {f3(float(top['macro_auc']))} macro AUC and the least
attended {f3(float(low['macro_auc']))}. But for the bag the weighting barely matters: with equal weights the same crops give
{val_ci(float(eq['delta']), float(eq['delta_lo']), float(eq['delta_hi']), True)}, and at most {f3(min(eqs), True)} under the
ablations ({ref('t_pool')}).</p>
<p>The most attended crop is not what carries the prediction either. Leaving it out and averaging the features of the other 15
crops, those the attention ranks lower, gives {f3(r15['macro_auc'])} macro AUC: {val_ci(r15['minus_top'], *r15['minus_top_ci'], True)}
above the most attended crop alone, and only {val_ci(r15['minus_bag'], *r15['minus_bag_ci'], True)} below the bag (clean images,
paired on the same images). What the bag gains over its best crop comes from combining the 16 crops, not from choosing among
them. This matches the crop sampling check of the methods: which crops are drawn hardly matters, their number and size do.</p>
{pooling_table()}
<p>On shuffled pixels the attention loses its preference for large crops ({pct(h1['share_224']) if h1 else '&ndash;'} of it on
the 224 px crops), and the most attended crop alone comes closer to the bag
({f3(float(top1['delta']), True) if top1 else '&ndash;'} against {f3(float(top['delta']), True)} on clean images): with no structure left,
the crops carry more nearly the same thing. The second-habitat signal of section 3 does not need the attention either (median AUC
{f3(sh['auc_crop_mean']['median'])} for the plain mean of the crops' outputs, {f3(sh['auc_bag']['median'])} for the bag).</p>
<p class=concl>The model spreads its attention over the 16 crops: large crops take most of it and small crops look at the
tail. The attention ranks the crops by how informative they are, but setting every weight equal costs almost nothing: the bag
works by combining many crops of the plumage: the 15 least attended crops together do almost as well as the bag.</p>
</section>"""

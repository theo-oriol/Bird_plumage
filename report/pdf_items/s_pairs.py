import csv
import os

import numpy as np

from common import RES, Svg, ACC, ACC2, INK, MUTED, f3, f2, pct, figure, matrix, load, ref, place_labels
from figs import axes

# ── Settings ─────────────────────────────────────────────────────────────────
# Section: which habitats the model tells apart (pairwise_check, pairwise_overlap, mixed_birds, habitat_gradient)
PC = load("pairwise_check.json")
NAMES = PC["habitat_names"]
ORDER = [0, 1, 2, 6, 8, 3, 4, 9, 7]  # hard pairs next to each other
SH = {0: "Forest", 1: "Savanna", 2: "Shrubland", 3: "Grassland", 4: "Desert", 5: "Marine Int.", 6: "Artificial-Terr.",
      7: "Neritic", 8: "Wetlands", 9: "Rocky Areas"}
OV = [r for r in csv.DictReader(open(os.path.join(RES, "pairwise_overlap.csv"))) if r["model"] == "main"]
OVK = {(r["a"], r["b"]): r for r in OV}
TRACK = list(csv.DictReader(open(os.path.join(RES, "mixed_birds_track.csv"))))
MB = load("mixed_birds.json")["summary"]
PO = load("pairwise_overlap.json")
HG = load("habitat_gradient.json")
# habitats left out of the pairs: main habitat of too few images or families (pairwise_check.py)
_C = PC["main"]["counts"]
OUT = [h for h in range(len(NAMES)) if h not in PC["main"]["ok"]]
OUT_TXT = ", ".join(f"{NAMES[h]} ({_C[str(h)]['n_img']} images, {_C[str(h)]['n_fam']} families)" for h in OUT)
OUT_NOTE = f" {' and '.join(NAMES[h] for h in OUT)} {'is' if len(OUT) == 1 else 'are'} not in the matrix (too few birds)." if OUT else ""


def short(name):
    return SH[NAMES.index(name)]


def fl(x):
    return float(x) if x not in ("", None, "nan") else float("nan")


# ── Matrix of pairwise AUCs ──────────────────────────────────────────────────
def auc_matrix(model="main"):
    m = PC[model]
    val = [[m["auc"][a][b] for b in ORDER] for a in ORDER]
    lo = [[m["lo"][a][b] for b in ORDER] for a in ORDER]
    hi = [[m["hi"][a][b] for b in ORDER] for a in ORDER]
    labs = [f"{SH[h]}<br><span class=ci>{m['counts'][str(h)]['n_fam']} fam.</span>" for h in ORDER]
    return matrix("t_pairs", "Pairwise AUC of the main model on clean images: birds of main habitat A against birds of main "
                  "habitat B, scored by output A / output B.", labs, val, lo, hi, lower=True,
                  note="Shading: darker = better separated (0.5 to 1). Grey: the 95% interval includes 0.5. Families: number of "
                  "families with that main habitat." + OUT_NOTE)


# ── Overlap against AUC ──────────────────────────────────────────────────────
def overlap_plot():
    x = np.array([fl(r["overlap"]) for r in OV])
    y = np.array([fl(r["auc"]) for r in OV])
    fit = np.polyfit(x, y, 1)
    res = y - np.polyval(fit, x)
    s = Svg(560, 250)
    X, Y = axes(s, 50, 16, 480, 190, 0, 0.6, 0.5, 1.0, xt=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], xlab="label overlap of the pair",
                ylab="pairwise AUC")
    s.path([(X(0), Y(fit[1])), (X(0.6), Y(np.polyval(fit, 0.6)))], ACC2, 1.4, dash="4,3")
    for xi, yi in zip(x, y):
        s.circle(X(xi), Y(yi), 3.4, ACC)
    for k in np.argsort(-np.abs(res))[:5]:
        r = OV[k]
        up = res[k] > 0
        s.text(X(x[k]) + 6, Y(y[k]) + (-5 if up else 11), f"{short(r['a'])} &ndash; {short(r['b'])}", "start", INK, 8.2)
    return figure("f_overlap", str(s), "One point per pair of habitats (main model): label overlap (share of the pair's images "
                  "whose label has both habitats) against the pairwise AUC of the matrix "
                  "above. Dashed: linear fit. Named: the five pairs furthest from it.")


def _pair(a, b):
    # the overlap row of a pair, whichever order it was stored in
    return OVK.get((a, b)) or OVK.get((b, a))


def overlap_matrix():
    # row: main habitat of the bird; cell: share of these images whose label also has the column habitat
    val = []
    for a in ORDER:
        row = []
        for b in ORDER:
            r = _pair(NAMES[a], NAMES[b]) if a != b else None
            if r is None:
                row.append(None)
                continue
            row.append(fl(r["share_a_uses_b"] if r["a"] == NAMES[a] else r["share_b_uses_a"]))
        val.append(row)
    return matrix("t_overlap", "Label overlap: share of the images of main habitat A (row) whose label also has habitat B "
                  "(column).", [SH[h] for h in ORDER], val, vlo=0, vhi=0.6, fmt=lambda v: pct(v),
                  note="Darker = more overlap (0 to 60%). Not symmetric: most Savanna birds also use Shrubland, but few "
                  "Shrubland birds use Savanna. The overlap of a pair below is the share of all its images (main habitat A or B) "
                  "that have both habitats." + OUT_NOTE)


def pure_matrix():
    # second line: gain over all birds (pure - all), in parentheses when its interval includes 0
    val, lo, hi, gain = [], [], [], []
    for a in ORDER:
        rv, rl, rh, rg = [], [], [], []
        for b in ORDER:
            r = _pair(NAMES[a], NAMES[b]) if a != b else None
            rv.append(fl(r["auc_pure"]) if r else None)
            rl.append(fl(r["auc_pure_lo"]) if r else None)
            rh.append(fl(r["auc_pure_hi"]) if r else None)
            g = ""
            if r and fl(r["delta"]) is not None:
                t = f3(fl(r["delta"]), True)
                g = f'<br><span class=gain>{t if fl(r["delta_lo"]) > 0 or fl(r["delta_hi"]) < 0 else f"({t})"}</span>'
            rg.append(g)
        val.append(rv)
        lo.append(rl)
        hi.append(rh)
        gain.append(rg)
    return matrix("t_pure", "Pairwise AUC on pure birds only (main model, clean images): birds that use A and not B against "
                  "birds that use B and not A.", [SH[h] for h in ORDER], val, lo, hi, lower=True, sub=gain,
                  note="Same layout and shading as the matrix of all birds. Below each AUC: the gain over all birds (pure "
                  "&minus; all), in parentheses when its 95% interval includes 0. Grey: the 95% interval of the AUC includes 0.5; "
                  "&ndash;: too few pure birds." + OUT_NOTE)


# ── Habitat centres in PCA space ─────────────────────────────────────────────
def pca_plot(model="main"):
    m = HG[model]
    labs = ["Forest", "Savanna", "Shrubland", "Grassland", "Desert", "Artificial-T.", "Neritic", "Wetlands", "Rocky"]
    s = Svg(640, 260)
    for p, (key, vkey, title) in enumerate((("centres_labels", "var_labels", "A. Habitat labels"),
                                            ("centres_model", "var_model", "B. Model outputs"))):
        c = np.array(m[key])
        c = c * np.sign(c[0] if c[0, 0] != 0 else 1)  # Forest on the positive side of both axes
        lo, hi = c.min(0), c.max(0)
        pad = (hi - lo) * 0.18
        x0 = 30 + p * 320
        X = lambda v: x0 + (v - lo[0] + pad[0]) / (hi[0] - lo[0] + 2 * pad[0]) * 270  # noqa: E731
        Y = lambda v: 30 + 200 - (v - lo[1] + pad[1]) / (hi[1] - lo[1] + 2 * pad[1]) * 200  # noqa: E731
        s.rect(x0, 30, 270, 200, "none", "#cfcfcf", 0.8)
        s.text(x0, 20, title, "start", INK, 9.5, weight=600)
        var = m[vkey]
        s.text(x0 + 270, 244, f"axis 1: {pct(var[0])} of variance", "end", MUTED, 8.2)
        s.text(x0 - 6, 130, f"axis 2: {pct(var[1])}", "middle", MUTED, 8.2, rot=-90)
        pts = [(X(a), Y(b)) for a, b in c]
        for x, y in pts:
            s.circle(x, y, 3.6, ACC)
        place_labels(s, pts, labs)
    return figure("f_pca", str(s), "Habitat centres (mean position of the images whose main habitat it is) on the first two "
                  "axes of a principal component analysis of the labels (A, habitat shares) and of the model's log outputs (B), "
                  "main model, clean images. Axes have no unit; only the neighbours matter." + OUT_NOTE.replace("matrix", "figure"))


# ── Text ─────────────────────────────────────────────────────────────────────
def section():
    m = PC["main"]
    ok = m["ok"]
    vals = [(m["auc"][a][b], m["lo"][a][b], a, b) for i, a in enumerate(ok) for b in ok[i + 1:]]
    n_sig = sum(lo > 0.5 for _, lo, _, _ in vals)
    vmin, vmax = min(v[0] for v in vals), max(v[0] for v in vals)
    hard = sorted(vals)[:4]
    hard_txt = ", ".join(f"{SH[a]} &ndash; {SH[b]} ({f3(v)})" for v, _, a, b in hard)
    sh = PC["sham"]
    n_sig_sham = sum(sh["lo"][a][b] > 0.5 for i, a in enumerate(ok) for b in ok[i + 1:])
    r = PO["main"]["all"]
    gains = [r_ for r_ in OV if fl(r_["delta_lo"]) > 0]
    drops = [r_ for r_ in OV if fl(r_["delta_hi"]) < 0]
    tr_sig = [t for t in TRACK if fl(t["lo"]) > 0]
    rho = [fl(t["spearman"]) for t in TRACK]
    gm = HG["main"]
    within = [m["auc"][a][b] for a, b in ((1, 2), (1, 6), (2, 6), (3, 4), (3, 9), (4, 9), (7, 5))
              if m["auc"][a][b] == m["auc"][a][b]]
    groups_of = {0: 0, 1: 1, 2: 1, 6: 1, 3: 2, 4: 2, 9: 2, 7: 3, 8: 4}
    between = [v for v, _, a, b in vals if groups_of[a] != groups_of[b]]
    within = [v for v, _, a, b in vals if groups_of[a] == groups_of[b]]
    return f"""
<section class="sec" id="s2">
<h2><span class=n>2</span>Which habitats can the model tell apart?</h2>
<p class=lead>A per-habitat AUC asks whether birds that use a habitat score higher than birds that do not. Since three
quarters of the images include forest, most of the negatives are forest birds, and a score that only says "forest-looking or
not" already reaches much of each AUC. This section therefore compares the habitats two at a time.</p>
<p>Each image is given its <em>main habitat</em>, the one with the largest share in its label. For a pair A, B, only images of
main habitat A or B are kept and each is scored by output A divided by output B, so a general "not forest" level,
which raises or lowers both outputs together, cancels out. A habitat is tested only if it is the main habitat of at
least {PC['min_img']} images from {PC['min_fam']} families, so that its AUC and family-bootstrap interval do not rest on one or two
families{'; this leaves out ' + OUT_TXT + ', which is therefore absent from the matrices and the figure of this section' if OUT else ''}.
Main model, clean images.</p>
{auc_matrix()}
<p>All {len(vals)} pairs are told apart: {n_sig} of {len(vals)} intervals lie above 0.5 (sham model: {n_sig_sham}). The AUCs range
from {f3(vmin)} to {f3(vmax)}. Forest and Neritic are separated well from every other habitat; the hard pairs are among the
open and human-modified land habitats: {hard_txt}.</p>
<h3>Hard pairs share their birds</h3>
<p>Many species use several habitats, so the labels of some pairs overlap: the same birds count for both habitats. The
<em>overlap</em> of a pair is the share of its images whose label contains both habitats. The more two habitats overlap, the
harder they are to tell apart ({ref('t_overlap')}; Spearman {f2(r['spearman_auc_overlap'], True)} over the {r['n_pairs']} pairs,
{ref('f_overlap')}).</p>
{overlap_matrix()}
{overlap_plot()}
<p>Removing the shared birds and comparing only <em>pure</em> birds (A without B against B without A) improves {len(gains)} of
the {len(OV)} pairs (interval above 0) and lowers {len(drops)}; the gain grows with the overlap (Spearman
{f2(r['spearman_delta_overlap'], True)}). Much of the difficulty of the hard pairs is therefore in the labels. Some remains: even
among pure birds the AUC still falls with the overlap (Spearman {f2(r['spearman_auc_pure_overlap'], True)}), and the open land
habitats stay the hardest ({ref('t_pure')}).</p>
{pure_matrix()}
<p>Birds that use both habitats carry a weaker signal, not noise. On these mixed birds alone (main habitat A against main
habitat B), the median AUC is {f2(MB['mixed_median'])} against {f2(MB['pure_median_same_pairs'])} for pure birds of the same pairs,
but it stays above chance in {MB['mixed_above_chance']} of {MB['n_pairs_mixed_tested']} pairs. Among the birds that use a habitat,
the output for it rises with the habitat's share of the label (rank correlation {f2(min(rho))} to {f2(max(rho))}, interval
above 0 for {len(tr_sig)} of {len(TRACK)} habitats).</p>
<h3>The same neighbours in the labels and in the outputs</h3>
<p>{ref('f_pca')} places each habitat at the mean position of its birds, once in the space of the labels and once in
the space of the model's outputs. The neighbours are the same: Savanna, Shrubland and Artificial-Terrestrial close together,
Grassland, Desert and Rocky Areas together, Wetlands next to Neritic, Forest apart. The outputs are more concentrated: their
first two axes hold {pct(sum(gm['var_model'][:2]))} of the variance, against {pct(sum(gm['var_labels'][:2]))} for the labels.</p>
{pca_plot()}
<div class=box><h4>Five groups of habitats</h4>
<p class=noindent>The rest of the report also pools the habitats into five groups: <em>Forest</em>; <em>Sav/Shrub</em> (Savanna,
Shrubland, Artificial-Terrestrial); <em>Open/arid</em> (Grassland, Desert, Rocky Areas); <em>Sea</em> (Neritic, Marine
Intertidal); <em>Wetlands</em>. These are the habitats the model separates least well: the median pairwise AUC is
{f2(float(np.median(within)))} within groups and {f2(float(np.median(between)))} between groups. The groups are a reading aid, not a
claim that their habitats are the same; the per-habitat results are in section 1 and the appendix.</p></div>
<p class=concl>The model separates every pair of habitats, most of them well. The hard pairs are those whose labels overlap,
and they improve once the shared birds are removed; a residual confusion remains among Savanna, Shrubland and
Artificial-Terrestrial. The habitats it separates least well form five groups (Forest, Sav/Shrub, Open/arid, Sea, Wetlands;
median pairwise AUC {f2(float(np.median(within)))} within, {f2(float(np.median(between)))} between), which the rest of the report
uses alongside the single habitats.</p>
</section>"""


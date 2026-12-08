import csv
import os

from common import RES, HAB, ACC2, INK, MUTED, Svg, f2, heat, table, figure, load, ref
from figs import axes

# ── Settings ─────────────────────────────────────────────────────────────────
# Section: are birds that depend more on a habitat easier to detect? (regression_benchmark.json, pairwise_overlap.csv)
RB = load("regression_benchmark.json")
# pairs that improve on pure birds (section 2), to tie the two results together
OV = [r for r in csv.DictReader(open(os.path.join(RES, "pairwise_overlap.csv"))) if r["model"] == "main"]
PURE_UP = sum(float(r["delta_lo"]) > 0 for r in OV)
# habitat colours (as in the earlier report) and the colour of a significant point
PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
GOOD = "#2e7d32"
ROWS = [("reference", "No ablation"), ("A1", "A1 colour"), ("A2", "A2 greyscale"), ("A7", "A7 light/dark"),
        ("A5", "A5 spectrum"), ("A4_theta0_L101", "A4 along 101"), ("A4_theta90_L101", "A4 across 101"),
        ("A3_h16", "A3 16 px"), ("A3_h4", "A3 4 px"), ("A3_h1", "A3 1 px")]
HEAD = ["Forest", "Savanna", "Shrub&shy;land", "Grass&shy;land", "Desert", "Marine inter&shy;tidal", "Artif.-terr.", "Neritic",
        "Wet&shy;lands", "Rocky areas"]


def curves():
    # one panel per habitat: AUC of each share bin against non-users, in the habitat's colour; green points: p < 0.05
    W, ncol, ph, pw, gx, gy, x0, y0 = 740, 5, 118, 118, 22, 50, 40, 26
    s = Svg(W, y0 + 2 * (ph + gy) - 6)
    lo_ = RB["bin_lo"]
    for h, name in enumerate(RB["habitats"]):
        r = RB["reference"][name]
        row, col = divmod(h, ncol)
        X, Y = axes(s, x0 + col * (pw + gx), y0 + row * (ph + gy), pw, ph, 0, 0.9, 0.45, 1.02, xt=[0, 0.3, 0.6, 0.9],
                    yt=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], yfmt=lambda v: f"{v:.1f}" if col == 0 else "",
                    xlab="share bin (start)" if row == 1 and col == ncol - 1 else "", title=HAB[h])
        s.line(X(0), Y(0.5), X(0.9), Y(0.5), MUTED, 0.8, dash="3,3")
        ok = [(x, a) for x, a in zip(lo_, r["auc"]) if a is not None]
        if r["slope"] is not None and len(ok) >= 3:
            mx, my = sum(x for x, _ in ok) / len(ok), sum(a for _, a in ok) / len(ok)
            b0 = my - r["slope"] * mx
            s.path([(X(ok[0][0]), Y(b0 + r["slope"] * ok[0][0])), (X(ok[-1][0]), Y(b0 + r["slope"] * ok[-1][0]))],
                   INK, 1.1, dash="1.5,2.5")
        s.path([(X(x), Y(a)) for x, a in ok], PAL[h], 1.6)
        for x, a, p, n in zip(lo_, r["auc"], r["p"], r["n"]):
            if a is None:
                continue
            c = GOOD if (p is not None and p < 0.05) else ACC2
            s.circle(X(x), Y(min(a, 1.02)), 2.9, c)
            s.text(X(x), Y(min(a, 1.02)) - 5, f"{n:,}" if n < 10000 else f"{n / 1000:.0f}k", "middle", c, 5.6)
        sp = r["slope_p"]
        good = sp is not None and sp < 0.05
        ptxt = "&ndash;" if sp is None else ("p &lt; .001" if sp < 0.001 else f"p = {sp:.3f}")
        s.text(X(0) + 3, Y(0.45) - 4, f"slope {f2(r['slope'])}, {ptxt}", "start", GOOD if good else MUTED, 7.4)
    s.text(10, y0 + ph + gy / 2, "AUC", "middle", MUTED, 8.5, rot=-90)
    return figure("f_spec", str(s),
                  "AUC by share of the habitat (main model, clean images, 122,961 images): birds whose share of the habitat "
                  "falls in each bin of 0.1 against all birds that do not use it. Green points: the bin's birds score above "
                  "non-users (one-sided Mann&ndash;Whitney, p &lt; 0.05); grey: not. Small numbers: birds in the bin. Dotted: "
                  "linear fit (slope and its p in each panel, green when p &lt; 0.05); dashed: chance.")


def slope_table():
    rows = []
    for c, lab in ROWS:
        v = RB["slopes"].get(c)
        if v is None:
            continue
        tds = []
        for s in v:
            if s is None:
                tds.append('<td class="na">&ndash;</td>')
                continue
            bg, ink = heat(s, 0.35, (31, 78, 121) if s >= 0 else (155, 44, 44))
            tds.append(f'<td style="background:{bg};color:{ink}">{f2(s)}</td>')
        rows.append(f"<tr><td class=l>{lab}</td>{''.join(tds)}</tr>")
    return table("t_slope", "Slope of the AUC against the share of the habitat, on clean images and under the main ablations "
                 "(main model).", ["Ablation"] + HEAD, rows, "Blue: the AUC rises with the share (specialists easier to "
                 "detect); red: it falls; darker = steeper. Descriptive, no interval. A3: mean of the three shuffles.", "small")


def section():
    R = RB["reference"]
    rising = [n for n in RB["habitats"] if R[n]["slope_p"] is not None and R[n]["slope_p"] < 0.05 and R[n]["slope"] > 0]
    lowbin = {n: R[n]["auc"][0] for n in RB["habitats"]}
    topbin = {n: next(a for a in reversed(R[n]["auc"]) if a is not None) for n in RB["habitats"]}
    f = lambda n: f"{HAB[RB['habitats'].index(n)]} {f2(lowbin[n])} &rarr; {f2(topbin[n])}"  # noqa: E731
    flat = [HAB[RB["habitats"].index(n)] for n in RB["habitats"] if n not in rising]
    ref_sl = RB["slopes"]["reference"]
    forest = [RB["slopes"][c][0] for c, _ in ROWS if RB["slopes"].get(c)]
    return f"""
<section class="sec" id="s4">
<h2><span class=n>4</span>Are birds that depend more on a habitat easier to detect?</h2>
<p class=lead>A bird's label is a share of its habitat use, and a habitat counts as present as soon as its share is above 0.
Section 2 showed that birds using several habitats carry a weaker signal. Here the same question is asked by degree: are
specialists, for which the habitat makes up most of their habitat use, easier to detect than birds that use it a little?</p>
<p>For each habitat, the birds that use it are split into ten bins of their share (0&ndash;0.1, &hellip;, 0.9&ndash;1), and each bin
is scored against all birds that do not use the habitat ({ref('f_spec')}). The slope of a linear fit of these AUCs against the
bin centre says how much the AUC rises from birds that barely use the habitat to specialists. There is no bootstrap here:
the slopes are descriptive.</p>
{curves()}
<p>Specialists are easier to detect in {len(rising)} of 10 habitats (slope above 0, p &lt; 0.05), for example {f('Forest')},
{f('Shrubland')}, {f('Grassland')}, {f('Wetlands/Marine Coastal/ Artificial Aquatic')}, from the lowest to the highest bin.
Birds that use a habitat only a little are hard to detect, and they are many: they keep the AUCs of section 1 moderate.
{('No clear trend for ' + ' and '.join(flat) + ', which rest on few birds in most bins.') if flat else ''}</p>
{slope_table()}
<p>The trend survives the ablations ({ref('t_slope')}): Forest keeps a slope between {f2(min(forest))} and {f2(max(forest))}
under every condition shown (clean: {f2(ref_sl[0])}). Removing a cue lowers the AUCs, but specialists remain the easiest to
detect.</p>
<p class=concl>The more a bird depends on a habitat, the more clearly its plumage signals it. Birds with a small share of
a habitat are what keeps the per-habitat AUCs moderate. This is the same result as for the pure birds of section 2, seen by
degree: keeping only birds that use one habitat of a pair and not the other improved {PURE_UP} of {len(OV)} pairs, and here the
birds closest to pure, with a share near 1, are the easiest to detect.</p>
</section>"""

import csv
import html.entities
import json
import math
import os
import re

import numpy as np
import pandas as pd

from paths import HERE, RUNS_DIR

# ── Settings ─────────────────────────────────────────────────────────────────
# The six figures of the report, drawn as in the PDF, as standalone SVG files in results/figures/
# Reads results/data/ (run the other steps first) and metrics.csv of the runs
# Usage (from report/): python figures.py
RES = os.path.join(HERE, "results", "data")
OUT = os.path.join(HERE, "results", "figures")

# ── Palette (style of the report: one dark blue accent, greys) ───────────────
INK, MUTED, GRID, ACC, ACC2 = "#1a1a1a", "#6b6b6b", "#e4e4e4", "#1f4e79", "#a9a9a9"
GOOD = "#2e7d32"
SANS = "'Source Sans 3', 'Source Sans Pro', Arial, sans-serif"
HAB = ["Forest", "Savanna", "Shrubland", "Grassland", "Desert", "Marine Intertidal", "Artificial-Terrestrial", "Neritic",
       "Wetlands", "Rocky Areas"]
HAB_COL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
MODEL_COL = {"main": ACC, "sham": ACC2}


def load(name):
    return json.load(open(os.path.join(RES, name)))


def read_csv(name):
    return list(csv.DictReader(open(os.path.join(RES, name))))


def fl(x):
    return float(x) if x not in ("", None, "nan") else float("nan")


def f2(x):
    return f"{x:.2f}".replace("-", "&minus;")


def pct(x):
    return f"{100 * x:.0f}%"


# ── SVG primitives ───────────────────────────────────────────────────────────
class Svg:
    def __init__(self, w, h, size=9.5):
        self.w, self.h, self.size, self.items = w, h, size, []

    def add(self, s):
        self.items.append(s)

    def line(self, x1, y1, x2, y2, col=GRID, w=1, dash=None, cap="butt"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}" stroke-linecap="{cap}"{d}/>')

    def text(self, x, y, s, anchor="start", col=INK, size=None, weight=None, rot=None):
        a = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
        wt = f' font-weight="{weight}"' if weight else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{col}" font-size="{size or self.size}"{wt}{a}>{s}</text>')

    def circle(self, x, y, r=3.4, fill=ACC, ring="#fff"):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" stroke-width="1"/>')

    def rect(self, x, y, w, h, fill, stroke="none", sw=0):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def path(self, pts, col=ACC, w=1.6, fill="none", opacity=1, dash=None):
        if len(pts) == 0:
            return
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + (" Z" if fill != "none" else "")
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" stroke="{col if fill == "none" else "none"}" stroke-width="{w}" fill="{fill}" fill-opacity="{opacity}" stroke-linejoin="round" stroke-linecap="round"{ds}/>')

    def save(self, name):
        # standalone file: white background, HTML entities turned into characters (SVG is XML)
        body = "".join(self.items)
        body = re.sub(r"&(\w+);", lambda m: m.group(0) if m.group(1) in ("amp", "lt", "gt")
                      else chr(html.entities.name2codepoint[m.group(1)]), body)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
               f'style="font-family:{SANS};font-size:{self.size}px"><rect width="100%" height="100%" fill="#fff"/>{body}</svg>\n')
        path = os.path.join(OUT, name)
        open(path, "w", encoding="utf-8").write(svg)
        print(path)


def ticks(lo, hi, n=5):
    step = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(step))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= step), default=step)
    t0 = math.ceil(lo / step - 1e-9) * step
    return [round(t0 + i * step, 10) for i in range(int((hi - t0) / step + 1e-9) + 1)]


def axes(s, x0, y0, w, h, xlo, xhi, ylo, yhi, xt=None, yt=None, xlab="", ylab="", title="", yfmt=f2):
    # frame of one panel; returns the coordinate maps
    X = lambda v: x0 + (v - xlo) / (xhi - xlo) * w  # noqa: E731
    Y = lambda v: y0 + h - (v - ylo) / (yhi - ylo) * h  # noqa: E731
    for t in (yt if yt is not None else ticks(ylo, yhi, 4)):
        s.line(x0, Y(t), x0 + w, Y(t))
        s.text(x0 - 5, Y(t) + 3.2, yfmt(t), "end", MUTED, 8.5)
    for t in (xt if xt is not None else ticks(xlo, xhi, 5)):
        s.line(X(t), y0 + h, X(t), y0 + h + 3, MUTED)
        s.text(X(t), y0 + h + 13, f"{t:g}", "middle", MUTED, 8.5)
    s.line(x0, y0 + h, x0 + w, y0 + h, MUTED)
    if xlab:
        s.text(x0 + w, y0 + h + 25, xlab, "end", MUTED, 8.5)
    if ylab:
        s.text(x0 - 34, y0 + h / 2, ylab, "middle", MUTED, 8.5, rot=-90)
    if title:
        s.text(x0, y0 - 8, title, "start", INK, 9.5, weight=600)
    return X, Y


def legend(s, x, y, items):
    # items = [(label, colour, dash)]
    for lab, col, dash in items:
        s.line(x, y - 3, x + 18, y - 3, col, 1.8, dash)
        s.text(x + 23, y, lab)
        x += 23 + 5.3 * len(lab) + 20


def place_labels(s, pts, texts, size=8.2, cw=4.5):
    # greedy placement of point labels: first offset that hits neither a placed label nor another point
    boxes = []
    offs = [(6, 3, "start"), (6, -6, "start"), (6, 12, "start"), (-6, 3, "end"), (-6, -6, "end"), (-6, 12, "end"),
            (0, -8, "middle"), (0, 15, "middle"), (6, -15, "start"), (6, 21, "start"), (-6, -15, "end"), (-6, 21, "end")]
    for (x, y), t in sorted(zip(pts, texts), key=lambda p: p[0][1]):
        w = cw * len(t)
        for dx, dy, anc in offs:
            x0 = x + dx if anc == "start" else x + dx - w if anc == "end" else x - w / 2
            b = (x0, y + dy - size, x0 + w, y + dy + 1)
            hit = any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] for q in boxes)
            hit = hit or any(b[0] - 3 < px < b[2] + 3 and b[1] - 3 < py < b[3] + 3 for px, py in pts if (px, py) != (x, y))
            if not hit:
                break
        boxes.append(b)
        s.text(x + dx, y + dy, t, anc, INK, size)


# ── Figure 1: loss curves (metrics.csv of the runs) ──────────────────────────
def fig_loss():
    panels = [("Total (0.5 KL + 0.5 BCE)", "train_total", "val_loss"), ("KL, regression head", "kl", "val_kl"),
              ("BCE, classification head", "bce", "val_bce")]
    runs = {}
    for m in ("main", "sham"):
        runs[m] = []
        for k in range(3):
            df = pd.read_csv(f"{RUNS_DIR}/{m}_fold{k}/metrics.csv").set_index("epoch")
            df["train_total"] = 0.5 * df.kl + 0.5 * df.bce
            runs[m].append(df)
    W, pw, ph, gap, x0 = 640, 170, 120, 40, 46
    s = Svg(W, ph + 70)
    legend(s, x0, 12, [("Main, validation", ACC, None), ("Main, training", ACC, "4,3"), ("Sham, validation", ACC2, None),
                       ("Sham, training", ACC2, "4,3")])
    for p, (title, tr, va) in enumerate(panels):
        vals = np.concatenate([d[c].to_numpy() for m in runs for d in runs[m] for c in (tr, va)])
        lo, hi = np.nanpercentile(vals, 0.5), np.nanpercentile(vals, 99.5)
        pad = (hi - lo) * 0.08
        X, Y = axes(s, x0 + p * (pw + gap), 36, pw, ph, 1, 100, lo - pad, hi + pad, xt=[1, 25, 50, 75, 100],
                    xlab="epoch" if p == 2 else "", title=title, yfmt=lambda t: f"{t:.2f}")
        for m in ("main", "sham"):
            ep = runs[m][0].index.to_numpy()
            for col, dash in ((tr, "4,3"), (va, None)):
                arr = np.stack([d[col].to_numpy() for d in runs[m]])
                band = [(X(e), Y(v)) for e, v in zip(ep, arr.max(0))] + [(X(e), Y(v)) for e, v in zip(ep[::-1], arr.min(0)[::-1])]
                s.path(band, fill=MODEL_COL[m], opacity=0.12)
                s.path([(X(e), Y(v)) for e, v in zip(ep, arr.mean(0))], MODEL_COL[m], 1.6, dash=dash)
    s.save("fig1_loss.svg")


# ── Figure 2: macro AUC under ablation (regression_bootstrap.json) ───────────
def fig_macro():
    D = load("regression_bootstrap.json")
    conds = [("A1", "Colour removed"), ("A2", "Greyscale, lightness standardized"), ("A7", "Light/dark removed"),
             ("A5", "Spectral slope flattened"), ("A4_theta0_L101", "Blur along body, 101 px"),
             ("A4_theta90_L101", "Blur across body, 101 px"), ("A3_h56", "Blocks of 56 px shuffled"),
             ("A3_h16", "Blocks of 16 px shuffled"), ("A3_h4", "Blocks of 4 px shuffled"), ("A3_h1", "Pixels shuffled")]
    rows = ["reference"] + [c for c, _ in conds]
    labels = ["Clean images"] + [n for _, n in conds]
    series = [(name, col, [D[m][r] for r in rows]) for m, name, col in (("main", "Main", ACC), ("sham", "Sham", ACC2))]
    xlo, xhi, width, row, left, top = 0.45, 0.8, 600, 19, 200, 24
    h = top + row * len(labels) + 42
    s = Svg(width, h)
    x = lambda v: left + (v - xlo) / (xhi - xlo) * (width - left - 16)  # noqa: E731
    for t in ticks(xlo, xhi):
        s.line(x(t), top - 4, x(t), h - 38)
        s.text(x(t), h - 24, f2(t), "middle", MUTED)
    s.line(x(0.5), top - 4, x(0.5), h - 38, MUTED, 1, "3,3")
    s.text((left + width - 16) / 2, h - 6, "macro AUC", "middle", MUTED)
    for r, lab in enumerate(labels):
        y = top + r * row + row / 2
        s.text(left - 10, y + 3.4, lab, "end")
        for (name, col, e), dy in zip(series, (-3.5, 3.5)):
            v = e[r]
            s.line(x(max(v["macro_lo"], xlo)), y + dy, x(min(v["macro_hi"], xhi)), y + dy, col, 1.5, cap="round")
            s.circle(x(v["macro"]), y + dy, 3.4, col)
    lx = left
    for name, col, _ in series:
        s.circle(lx, 9, 3.4, col)
        s.text(lx + 8, 12.4, name)
        lx += 8 + 6.2 * len(name) + 24
    s.save("fig2_macro_auc.svg")


# ── Figure 3: label overlap against pairwise AUC (pairwise_overlap.csv) ──────
SHORT = ["Forest", "Savanna", "Shrubland", "Grassland", "Desert", "Marine Int.", "Artificial-Terr.", "Neritic", "Wetlands",
         "Rocky Areas"]  # in the order of habitat_names of pairwise_check.json


def fig_overlap():
    names = load("pairwise_check.json")["habitat_names"]
    short = lambda n: SHORT[names.index(n)]  # noqa: E731
    ov = [r for r in read_csv("pairwise_overlap.csv") if r["model"] == "main"]
    x = np.array([fl(r["overlap"]) for r in ov])
    y = np.array([fl(r["auc"]) for r in ov])
    fit = np.polyfit(x, y, 1)
    res = y - np.polyval(fit, x)
    s = Svg(560, 250)
    X, Y = axes(s, 50, 16, 480, 190, 0, 0.6, 0.5, 1.0, xt=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], xlab="label overlap of the pair",
                ylab="pairwise AUC")
    s.path([(X(0), Y(fit[1])), (X(0.6), Y(np.polyval(fit, 0.6)))], ACC2, 1.4, dash="4,3")
    for xi, yi in zip(x, y):
        s.circle(X(xi), Y(yi), 3.4, ACC)
    for k in np.argsort(-np.abs(res))[:5]:  # the five pairs furthest from the fit
        r = ov[k]
        s.text(X(x[k]) + 6, Y(y[k]) + (-5 if res[k] > 0 else 11), f"{short(r['a'])} &ndash; {short(r['b'])}", "start", INK, 8.2)
    s.save("fig3_overlap_auc.svg")


# ── Figure 4: habitat centres in PCA space (habitat_gradient.json) ───────────
def fig_pca():
    m = load("habitat_gradient.json")["main"]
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
        for px, py in pts:
            s.circle(px, py, 3.6, ACC)
        place_labels(s, pts, labs)
    s.save("fig4_habitat_pca.svg")


# ── Figure 5: AUC by share of the habitat (regression_benchmark.json) ────────
def fig_specialists():
    RB = load("regression_benchmark.json")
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
        ok = [(a, b) for a, b in zip(lo_, r["auc"]) if b is not None]
        if r["slope"] is not None and len(ok) >= 3:  # linear fit through the mean point
            mx, my = sum(a for a, _ in ok) / len(ok), sum(b for _, b in ok) / len(ok)
            b0 = my - r["slope"] * mx
            s.path([(X(ok[0][0]), Y(b0 + r["slope"] * ok[0][0])), (X(ok[-1][0]), Y(b0 + r["slope"] * ok[-1][0]))],
                   INK, 1.1, dash="1.5,2.5")
        s.path([(X(a), Y(b)) for a, b in ok], HAB_COL[h], 1.6)
        for a, b, p, n in zip(lo_, r["auc"], r["p"], r["n"]):
            if b is None:
                continue
            c = GOOD if (p is not None and p < 0.05) else ACC2
            s.circle(X(a), Y(min(b, 1.02)), 2.9, c)
            s.text(X(a), Y(min(b, 1.02)) - 5, f"{n:,}" if n < 10000 else f"{n / 1000:.0f}k", "middle", c, 5.6)
        sp = r["slope_p"]
        ptxt = "&ndash;" if sp is None else ("p &lt; .001" if sp < 0.001 else f"p = {sp:.3f}")
        s.text(X(0) + 3, Y(0.45) - 4, f"slope {f2(r['slope'])}, {ptxt}", "start",
               GOOD if sp is not None and sp < 0.05 else MUTED, 7.4)
    s.text(10, y0 + ph + gy / 2, "AUC", "middle", MUTED, 8.5, rot=-90)
    s.save("fig5_auc_by_share.svg")


# ── Figure 6: attention by crop position (attention_position.csv) ────────────
def fig_attention():
    pos = read_csv("attention_position.csv")
    rows = lambda axis, view, size: [r for r in pos if r["axis"] == axis and r["view"] == view and r["crop_size"] == size]  # noqa: E731
    s = Svg(640, 210)
    legend(s, 50, 12, [("128 px crops", ACC, None), ("224 px crops", ACC2, None), ("one view (back, belly, side)", MUTED, "2,2")])
    for p, (axis, title, names) in enumerate((("body", "A. Along the body", ["head", "middle", "tail"]),
                                              ("height", "B. In height", ["top", "middle", "bottom"]))):
        X, Y = axes(s, 50 + p * 310, 40, 250, 130, 0, 1, 0.85, 1.2, xt=[], yt=[0.9, 1.0, 1.1, 1.2], title=title,
                    ylab="attention / mean of the size" if p == 0 else "")
        for t, xv in zip(names, (0, 0.5, 1)):
            s.text(X(xv), 183, t, "middle", MUTED, 8.5)
        s.line(X(0), Y(1), X(1), Y(1), MUTED, 0.8, "3,3")
        for size, col in (("128", ACC), ("224", ACC2)):
            for view in ("Back", "Belly", "Side"):
                s.path([(X((int(q["bin"]) + 0.5) / 5), Y(float(q["att_ratio"]))) for q in rows(axis, view, size)],
                       col, 0.8, dash="2,2", opacity=0.7)
            r = rows(axis, "all", size)
            pts = [(X((int(q["bin"]) + 0.5) / 5), Y(float(q["att_ratio"]))) for q in r]
            s.path(pts, col, 1.8)
            for (px, py), q in zip(pts, r):
                s.line(px, Y(float(q["att_ratio_lo"])), px, Y(float(q["att_ratio_hi"])), col, 1.2)
                s.circle(px, py, 3, col)
    s.save("fig6_attention_position.svg")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_loss, fig_macro, fig_overlap, fig_pca, fig_specialists, fig_attention):
        f()

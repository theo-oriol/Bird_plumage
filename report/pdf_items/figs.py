import os
import sys

import numpy as np
import pandas as pd

from common import Svg, ticks, ACC, ACC2, INK, MUTED, f2

# ── Settings ─────────────────────────────────────────────────────────────────
# Figures drawn as inline SVG in the report's style
sys.path.insert(0, os.environ.get("REPORT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # paths.py
from paths import RUNS_DIR as RUNS  # noqa: E402
MODEL_COL = {"main": ACC, "sham": ACC2}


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


def loss_curves():
    panels = [("Total (0.5 KL + 0.5 BCE)", "train_total", "val_loss"), ("KL, regression head", "kl", "val_kl"),
              ("BCE, classification head", "bce", "val_bce")]
    runs = {}
    for m in ("main", "sham"):
        dfs = []
        for k in range(3):
            df = pd.read_csv(f"{RUNS}/{m}_fold{k}/metrics.csv").set_index("epoch")
            df["train_total"] = 0.5 * df.kl + 0.5 * df.bce
            dfs.append(df)
        runs[m] = dfs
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
    return str(s)


def small_multiples(panels, ncol, xlo, xhi, ylo, yhi, xlab="", ylab="", W=640, ph=86, xt=None, yt=None, xfmt=None):
    # panels = [(title, [(xs, ys, colour, dash, width)], [(x, y, lo, hi, colour)])]
    nrow = (len(panels) + ncol - 1) // ncol
    gapx, gapy, x0, y0 = 26, 44, 40, 22
    pw = (W - x0 - (ncol - 1) * gapx - 8) / ncol
    s = Svg(W, y0 + nrow * (ph + gapy))
    for p, (title, lines, pts) in enumerate(panels):
        r, c = divmod(p, ncol)
        X, Y = axes(s, x0 + c * (pw + gapx), y0 + r * (ph + gapy), pw, ph, xlo, xhi, ylo, yhi, xt=xt, yt=yt,
                    xlab=xlab if r == nrow - 1 and c == ncol - 1 else "", title=title)
        for xs, ys, col, dash, w in lines:
            s.path([(X(a), Y(b)) for a, b in zip(xs, ys) if b == b], col, w, dash=dash)
        for x, y, lo, hi, col in pts:
            if y != y:
                continue
            s.line(X(x), Y(max(lo, ylo)), X(x), Y(min(hi, yhi)), col, 1.3, cap="round")
            s.circle(X(x), Y(y), 3, col)
    if ylab:
        s.text(10, y0 + nrow * (ph + gapy) / 2, ylab, "middle", MUTED, 8.5, rot=-90)
    return str(s)

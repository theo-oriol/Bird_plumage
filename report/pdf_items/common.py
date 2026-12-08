import html
import json
import math
import os
import re

import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("REPORT_RESULTS", os.path.join(os.path.dirname(HERE), "results"))  # report/results of the repository
RES = os.path.join(RESULTS, "data")  # what the report reads


def load(name):
    return json.load(open(os.path.join(RES, name)))


def folds_txt(ks):
    # [1, 2] -> "folds 1 and 2", [0, 1, 2] -> "the three folds"
    if len(ks) == 3:
        return "the three folds"
    return f"fold {ks[0]}" if len(ks) == 1 else "folds " + ", ".join(map(str, ks[:-1])) + f" and {ks[-1]}"


# ── Names ────────────────────────────────────────────────────────────────────
HAB = ["Forest", "Savanna", "Shrubland", "Grassland", "Desert", "Marine Intertidal", "Artificial-Terrestrial", "Neritic",
       "Wetlands", "Rocky Areas"]
GRP = ["Forest", "Sav/Shrub", "Open/arid", "Sea", "Wetlands"]
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
PAIR_NAMES = [f"{GRP[a]} vs. {GRP[b]}" for a, b in PAIRS]
COND = {"A1": "Colour removed", "A2": "Greyscale, lightness standardized", "A5": "Spectral slope flattened",
        "A7": "Light/dark removed", "A4_theta0_L17": "Blur along body, 17 px", "A4_theta0_L41": "Blur along body, 41 px",
        "A4_theta0_L101": "Blur along body, 101 px", "A4_theta90_L17": "Blur across body, 17 px",
        "A4_theta90_L41": "Blur across body, 41 px", "A4_theta90_L101": "Blur across body, 101 px",
        "A3_h56": "Blocks of 56 px shuffled", "A3_h16": "Blocks of 16 px shuffled", "A3_h4": "Blocks of 4 px shuffled",
        "A3_h1": "Pixels shuffled", "A6_blue": "Blue removed", "A6_purple": "Purple removed", "A6_red": "Red removed",
        "A6_yellow": "Yellow removed", "A6_green": "Green removed", "A6_rufous": "Rufous removed",
        "A6_light_brown": "Light brown removed", "A6_dark_brown": "Dark brown removed"}

# ── Palette (style A: one dark blue accent, greys) ───────────────────────────
INK, MUTED, GRID, ACC, ACC2, NEG = "#1a1a1a", "#6b6b6b", "#e4e4e4", "#1f4e79", "#a9a9a9", "#9b2c2c"
SANS = "'Source Sans 3', sans-serif"


# ── Numbers ──────────────────────────────────────────────────────────────────
def f3(x, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "&ndash;"
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "&minus;")


def f2(x, sign=False):
    s = f"{x:+.2f}" if sign else f"{x:.2f}"
    return s.replace("-", "&minus;")


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def sig(lo, hi, null=0.0):
    return lo is not None and not (lo <= null <= hi)


def ci_txt(lo, hi, sign=False):
    return f"[{f3(lo, sign)}, {f3(hi, sign)}]"


def val_ci(v, lo, hi, sign=False):
    # inline text: "0.743 [0.717, 0.763]"
    return f"{f3(v, sign)} {ci_txt(lo, hi, sign)}"


def cell(v, lo=None, hi=None, sign=False, null=0.0, two_lines=False, test=True):
    # table cell: value with its interval in small grey; grey value when the interval includes the null
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '<td class="na">&ndash;</td>'
    ns = test and lo is not None and not sig(lo, hi, null)
    ci = "" if lo is None else f'{"<br>" if two_lines else " "}<span class="ci">{f3(lo, sign)}, {f3(hi, sign)}</span>'
    return f'<td{" class=ns" if ns else ""}>{f3(v, sign)}{ci}</td>'


# ── Numbering of tables and figures ──────────────────────────────────────────
class Refs:
    def __init__(self):
        self.n = {"Table": 0, "Figure": 0}
        self.lab = {}

    def new(self, kind, key):
        self.n[kind] += 1
        self.lab[key] = f"{kind} {self.n[kind]}"
        return self.lab[key]

    def __call__(self, key):
        return self.lab.get(key, f"[{key}]")

    def reset(self):
        # second pass: numbers again from 1, labels of the first pass kept for forward references
        self.n = {"Table": 0, "Figure": 0}


REFS = Refs()


def ref(key):
    # "Table 3" / "Figure 2"; build.py renders twice so forward references resolve
    return REFS(key)


def table(key, caption, head, rows, note="", cls=""):
    lab = REFS.new("Table", key)
    th = "".join(f'<th{" class=l" if i == 0 else ""}>{h}</th>' for i, h in enumerate(head))
    out = (f'<figure class="tab {cls}"><figcaption><b>{lab}.</b> {caption}</figcaption>'
           f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(rows)}</tbody></table>")
    if note:
        out += f'<p class="tnote">{note}</p>'
    return out + "</figure>"


def tr(label, cells, cls=""):
    return f'<tr{f" class={cls}" if cls else ""}><td class=l>{label}</td>{"".join(cells)}</tr>'


def group_row(label, ncol):
    return f'<tr class="grp"><td class=l colspan={ncol}>{label}</td></tr>'


def figure(key, svg, caption, cls=""):
    lab = REFS.new("Figure", key)
    return f'<figure class="fig {cls}">{svg}<figcaption><b>{lab}.</b> {caption}</figcaption></figure>'


def esc(s):
    return html.escape(str(s))


# ── SVG primitives ───────────────────────────────────────────────────────────
class Svg:
    def __init__(self, w, h, size=9.5):
        self.w, self.h, self.items = w, h, []
        self.size = size

    def add(self, s):
        self.items.append(s)

    def line(self, x1, y1, x2, y2, col=GRID, w=1, dash=None, cap="butt"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}" stroke-linecap="{cap}"{d}/>')

    def text(self, x, y, s, anchor="start", col=INK, size=None, weight=None, rot=None, italic=False):
        a = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
        wt = f' font-weight="{weight}"' if weight else ""
        it = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{col}" font-size="{size or self.size}"{wt}{it}{a}>{s}</text>')

    def circle(self, x, y, r=3.4, fill=ACC, ring="#fff"):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" stroke-width="1"/>')

    def rect(self, x, y, w, h, fill, stroke="none", sw=0, title=None):
        t = f"<title>{title}</title>" if title else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}">{t}</rect>')

    def path(self, pts, col=ACC, w=1.6, fill="none", opacity=1, dash=None):
        if len(pts) == 0:
            return
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        if fill != "none":
            d += " Z"
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" stroke="{col if fill == "none" else "none"}" stroke-width="{w}" fill="{fill}" fill-opacity="{opacity}" stroke-linejoin="round" stroke-linecap="round"{ds}/>')

    def __str__(self):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" width="100%" style="font-family:{SANS};font-size:{self.size}px">'
                + "".join(self.items) + "</svg>")


def ticks(lo, hi, n=5):
    step = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(step))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= step), default=step)
    t0 = math.ceil(lo / step - 1e-9) * step
    return [round(t0 + i * step, 10) for i in range(int((hi - t0) / step + 1e-9) + 1)]


def dot_ci_plot(labels, series, xlo, xhi, xlabel="AUC", width=520, row=19, left=130, ref=None, legend=True):
    # horizontal dot-and-interval plot: series = [(name, colour, values, los, his)]
    ns = len(series)
    top = 24 if legend and ns > 1 else 8
    h = top + row * len(labels) + 42
    s = Svg(width, h)
    x = lambda v: left + (v - xlo) / (xhi - xlo) * (width - left - 16)  # noqa: E731
    for t in ticks(xlo, xhi):
        s.line(x(t), top - 4, x(t), h - 38)
        s.text(x(t), h - 24, f2(t) if xhi - xlo < 1 else f"{t:g}", "middle", MUTED)
    if ref is not None:
        s.line(x(ref), top - 4, x(ref), h - 38, MUTED, 1, "3,3")
    s.text((left + width - 16) / 2, h - 6, xlabel, "middle", MUTED)
    off = [0] if ns == 1 else list(np.linspace(-3.5, 3.5, ns))
    for r, lab in enumerate(labels):
        y = top + r * row + row / 2
        s.text(left - 10, y + 3.4, lab, "end")
        for (name, col, v, lo, hi), dy in zip(series, off):
            if v[r] is None or (isinstance(v[r], float) and math.isnan(v[r])):
                continue
            if lo is not None:
                s.line(x(max(lo[r], xlo)), y + dy, x(min(hi[r], xhi)), y + dy, col, 1.5, cap="round")
            s.circle(x(v[r]), y + dy, 3.4, col)
    if legend and ns > 1:
        lx = left
        for name, col, *_ in series:
            s.circle(lx, 9, 3.4, col)
            s.text(lx + 8, 12.4, name)
            lx += 8 + 6.2 * len(name) + 24
    return str(s)


def heat(v, vmax, col=(31, 78, 121)):
    # white -> colour, by |v| / vmax
    t = min(abs(v) / vmax, 1) if vmax else 0
    rgb = tuple(round(255 + t * (c - 255)) for c in col)
    return f"rgb{rgb}", ("#fff" if t > 0.6 else INK)


# ── Page ─────────────────────────────────────────────────────────────────────
def contents(body):
    # table of contents from the h2 of every section, on its own page before the first section; the page numbers
    # (<span class=pg>) are filled by print_pdf.py once the page of each heading is known
    rows, k = [], 0

    def tag(m):
        nonlocal k
        k += 1
        sid = m.group(2) or f"p{k}"
        n, title = m.group(3) or "", re.sub(r"<[^>]+>", "", m.group(4))
        rows.append(f'<li><a href="#{sid}"><span class=tn>{n}</span><span class=tt>{title}</span><span class=dots></span>'
                    f'<span class=pg data-id="{sid}"></span></a></li>')
        return f'<section class="{m.group(1)}" id="{sid}">'

    pat = r'<section class="(\w+)"(?: id="([^"]+)")?>(?=\s*<h2>(?:<span class=n>([^<]*)</span>)?(.*?)</h2>)'
    body = re.sub(pat, tag, body, flags=re.S)
    toc = f'<nav class="toc"><h2>Contents</h2><ol>{"".join(rows)}</ol></nav>'
    i = body.find("<section")
    return body[:i] + toc + body[i:]


def page(title, body):
    css = open(os.path.join(HERE, "style.css")).read()
    return (f"<!doctype html><html lang=en><head><meta charset=utf-8><title>{title}</title>"
            f"<style>{css}</style></head><body>{contents(body)}</body></html>")


# ── Multiple testing ─────────────────────────────────────────────────────────
def pval(est, lo, hi):
    # two-sided p-value from a 95% interval, normal approximation
    se = (hi - lo) / (2 * 1.959964)
    if est is None or not se > 0 or math.isnan(est):
        return 1.0
    return math.erfc(abs(est) / se / math.sqrt(2))


def bh(ps, q=0.05):
    # Benjamini-Hochberg: which p-values are kept
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    k = -1
    for r, i in enumerate(order):
        if ps[i] <= q * (r + 1) / len(ps):
            k = r
    keep = [False] * len(ps)
    for r in range(k + 1):
        keep[order[r]] = True
    return keep


def seq(v, lo, hi, col=(31, 78, 121)):
    # sequential shading for AUC-like values: white at lo, colour at hi
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    rgb = tuple(round(255 + 0.85 * t * (c - 255)) for c in col)
    return f"rgb{rgb}", ("#fff" if t > 0.62 else INK)


def matrix(key, caption, labels, val, lo=None, hi=None, vlo=0.5, vhi=1.0, null=0.5, lower=False, note="", diverging=False,
           sign=False, fmt=None, sub=None):
    # heat-map table: val[i][j] (None = not tested); grey text when the interval includes the null.
    # sequential: white at vlo, blue at vhi; diverging: blue above the null, red below, full at |v - null| = vhi - null
    fmt = fmt or (lambda v: f3(v, sign))
    sub = sub or [[""] * len(labels) for _ in labels]  # second line of a cell (html)
    head = "".join(f"<th>{c}</th>" for c in labels)
    rows = []
    for i, r in enumerate(labels):
        tds = []
        for j in range(len(labels)):
            v = val[i][j]
            if i == j or (lower and j > i):
                tds.append('<td class="mx na"></td>')
            elif v is None or v != v:
                tds.append('<td class="mx na">&ndash;</td>')
            elif lo is None or sig(lo[i][j], hi[i][j], null):
                if diverging:
                    bg, ink = heat(v - null, vhi - null, (31, 78, 121) if v >= null else (155, 44, 44))
                else:
                    bg, ink = seq(v, vlo, vhi)
                tds.append(f'<td class="mx" style="background:{bg};color:{ink}">{fmt(v)}{sub[i][j]}</td>')
            else:
                tds.append(f'<td class="mx ns">{fmt(v)}{sub[i][j]}</td>')
        rows.append(f"<tr><td class=l>{r}</td>{''.join(tds)}</tr>")
    lab = REFS.new("Table", key)
    out = (f'<figure class="tab mxt"><figcaption><b>{lab}.</b> {caption}</figcaption>'
           f"<table><thead><tr><th class=l></th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>")
    return out + (f'<p class="tnote">{note}</p>' if note else "") + "</figure>"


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

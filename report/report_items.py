import html
import html.entities
import os
import re
import sys

# ── Settings ─────────────────────────────────────────────────────────────────
# Every table and figure of report.pdf, drawn by the same code as the report (pdf_items/), in results/report_items/:
#   figures/fig<N>_<key>.svg   the figures, standalone SVG
#   tables/table<N>_<key>.csv  the tables, one cell per column; intervals as "value [lo, hi]"
#   index.html                 every table and figure with its caption, numbered and styled as in the report
# Reads results/data/ (run the other steps first) and metrics.csv of the runs (figure 1)
# Usage (from report/): python report_items.py
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["REPORT_RESULTS"] = os.path.join(HERE, "results")
os.environ.setdefault("REPORT_DIR", HERE)
sys.path.insert(0, os.path.join(HERE, "pdf_items"))
OUT = os.path.join(HERE, "results", "report_items")

import common  # noqa: E402

# ── Capture of every table and figure ────────────────────────────────────────
# common.table / matrix / figure are wrapped before the sections import them; the sections then run as in the report
ITEMS = {}  # key -> (label, caption, html, svg)
_table, _matrix, _figure = common.table, common.matrix, common.figure


def _caption(out):
    m = re.search(r"<figcaption><b>[^<]*</b>\s*(.*?)</figcaption>", out, re.S)
    return m.group(1) if m else ""


def table(key, *a, **k):
    out = _table(key, *a, **k)
    ITEMS[key] = (common.REFS(key), _caption(out), out, None)
    return out


def matrix(key, *a, **k):
    out = _matrix(key, *a, **k)
    ITEMS[key] = (common.REFS(key), _caption(out), out, None)
    return out


def figure(key, svg, *a, **k):
    out = _figure(key, svg, *a, **k)
    ITEMS[key] = (common.REFS(key), _caption(out), out, svg)
    return out


common.table, common.matrix, common.figure = table, matrix, figure

import s_aoh, s_attention, s_cues, s_findings, s_habitats, s_lineage, s_methods, s_overview  # noqa: E402,E401
import s_pairs, s_scripts, s_second, s_specialists, s_viewsex  # noqa: E402,E401

RB = common.load("regression_bootstrap.json")
N_IMG = sum(RB["main"]["reference"]["n"] if isinstance(RB["main"]["reference"]["n"], list) else [RB["main"]["reference"]["n"]])
N_FAM = RB["n_families"]


def body():
    # same sections, in the same order, as the report (numbers of tables and figures match)
    return (s_findings.section() + s_methods.section(N_IMG, N_FAM) + s_aoh.section() + s_overview.section()
            + s_pairs.section() + s_second.section() + s_specialists.section() + s_lineage.section() + s_cues.section()
            + s_attention.section() + s_viewsex.section()
            + s_habitats.model_table("t_main", "main", "Main model (trained under ablation): AUC per habitat.")
            + s_habitats.model_table("t_sham", "sham", "Sham model (trained on clean images only): AUC per habitat.")
            + s_habitats.model_table("t_diff", "diff", "Main &minus; sham: difference in AUC per habitat, clean and under each ablation.")
            + s_scripts.section())


# ── Writers ──────────────────────────────────────────────────────────────────
def entities(s):
    # HTML entities -> characters (SVG is XML; CSV is plain text), &amp; &lt; &gt; kept for XML
    return re.sub(r"&(\w+);", lambda m: m.group(0) if m.group(1) in ("amp", "lt", "gt")
                  else chr(html.entities.name2codepoint.get(m.group(1), 0xFFFD)), s)


def text(cell, head=False):
    # one table cell as plain text: interval "lo, hi" -> "[lo, hi]" (in a header, a note -> "(note)"), line breaks -> spaces
    cell = re.sub(r"<span class=\"?ci\"?>(.*?)</span>", r" (\1)" if head else r" [\1]", cell, flags=re.S)
    cell = re.sub(r"<br\s*/?>", " ", cell)
    cell = re.sub(r"<[^>]+>", "", cell)
    return re.sub(r"\s+", " ", html.unescape(cell).replace("\u00ad", "")).strip()


def write_svg(path, svg):
    m = re.match(r'<svg viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*?style="([^"]*)">(.*)</svg>$', svg, re.S)
    w, h, style, inner = m.groups()
    open(path, "w", encoding="utf-8").write(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="{style}">'
        f'<rect width="100%" height="100%" fill="#fff"/>{entities(inner)}</svg>\n')


def write_csv(path, out):
    import csv
    rows = []
    for tr_ in re.findall(r"<tr[^>]*>(.*?)</tr>", out, re.S):
        rows.append([text(c, t == "h") for t, c in re.findall(r"<t([hd])[^>]*>(.*?)</t[hd]>", tr_, re.S)])
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def slug(key):
    return re.sub(r"^[tf]_", "", key)


if __name__ == "__main__":
    body()  # first pass: numbers every table and figure, so the second pass can refer forward
    common.REFS.reset()
    ITEMS.clear()
    body()
    for sub in ("figures", "tables"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    parts = []
    for key, (lab, cap, out, svg) in sorted(ITEMS.items(), key=lambda kv: (kv[1][0].split()[0], int(kv[1][0].split()[1]))):
        n = lab.split()[1]
        if svg is not None:
            name = f"figures/fig{n}_{slug(key)}.svg"
            write_svg(os.path.join(OUT, name), svg)
        else:
            name = f"tables/table{n}_{slug(key)}.csv"
            write_csv(os.path.join(OUT, name), out)
        parts.append(f'<p class="file"><code>{name}</code></p>{out}')
        print(name)
    css = open(os.path.join(HERE, "pdf_items", "style.css")).read()
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(
        f"<!doctype html><html lang=en><head><meta charset=utf-8><title>Tables and figures</title><style>{css}"
        "body{max-width:180mm;margin:0 auto;padding:12mm}.file{font-size:8pt;color:#6b6b6b;margin:18pt 0 2pt}</style>"
        f"</head><body><h1>Tables and figures of the report</h1>{''.join(parts)}</body></html>\n")
    print(f"{len(ITEMS)} items in {OUT}")

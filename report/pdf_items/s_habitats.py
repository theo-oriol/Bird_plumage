from common import f3, pval, bh, heat, table, group_row, load

# ── Settings ─────────────────────────────────────────────────────────────────
# Sections 1-3: per-habitat AUC of each model under every ablation, and main - sham (regression_bootstrap.json)
ROWS = [("Clean images", ["reference"]),
        ("Colour and lightness", ["A1", "A2", "A7", "A5"]),
        ("Blur", ["A4_theta0_L17", "A4_theta0_L41", "A4_theta0_L101", "A4_theta90_L17", "A4_theta90_L41", "A4_theta90_L101"]),
        ("Shuffling (mean of 3 draws)", ["A3_h56", "A3_h16", "A3_h4", "A3_h1"]),
        ("One colour removed", ["A6_blue", "A6_purple", "A6_red", "A6_yellow", "A6_green", "A6_rufous", "A6_light_brown",
                                "A6_dark_brown"])]
SHORT = {"reference": "No ablation", "A1": "A1 colour", "A2": "A2 greyscale", "A7": "A7 light/dark", "A5": "A5 spectrum",
         "A4_theta0_L17": "A4 along 17", "A4_theta0_L41": "A4 along 41", "A4_theta0_L101": "A4 along 101",
         "A4_theta90_L17": "A4 across 17", "A4_theta90_L41": "A4 across 41", "A4_theta90_L101": "A4 across 101",
         "A3_h56": "A3 56 px", "A3_h16": "A3 16 px", "A3_h4": "A3 4 px", "A3_h1": "A3 1 px",
         "A6_blue": "A6 blue", "A6_purple": "A6 purple", "A6_red": "A6 red", "A6_yellow": "A6 yellow", "A6_green": "A6 green",
         "A6_rufous": "A6 rufous", "A6_light_brown": "A6 light brown", "A6_dark_brown": "A6 dark brown"}
HEAD_HAB = ["Forest", "Savanna", "Shrub&shy;land", "Grass&shy;land", "Desert", "Marine inter&shy;tidal", "Artif.-terr.",
            "Neritic", "Wet&shy;lands", "Rocky areas"]
VMAX = 0.15
D = load("regression_bootstrap.json")


def head():
    return ["Ablation"] + [f"{h}<br><span class=ci>{100 * p:.0f}%</span>" for h, p in zip(HEAD_HAB, D["prevalence"])] + ["Mean"]


def cells_of(e, diff=False):
    # (auc, lo, hi, delta, dlo, dhi) per habitat and for the mean
    if diff:
        return ([(None, None, None, d, lo, hi) for d, lo, hi in zip(e["diff"], e["diff_lo"], e["diff_hi"])]
                + [(None, None, None, e["macro"], e["macro_lo"], e["macro_hi"])])
    out = [(a, lo, hi, d, dlo, dhi) for a, lo, hi, d, dlo, dhi in
           zip(e["auc"], e["auc_lo"], e["auc_hi"], e["delta"], e["delta_lo"], e["delta_hi"])]
    return out + [(e["macro"], e["macro_lo"], e["macro_hi"], e["macro_delta"], e["macro_delta_lo"], e["macro_delta_hi"])]


def model_table(key, model, caption):
    M = D["diff"] if model == "diff" else D[model]
    tests = [(c, i, pval(x[3], x[4], x[5])) for _, cs in ROWS for c in cs if c != "reference" or model == "diff"
             for i, x in enumerate(cells_of(M[c], model == "diff"))]
    kept = dict(((c, i), k) for (c, i, _), k in zip(tests, bh([t[2] for t in tests])))
    nsig = sum(1 for c, i, _ in tests if _sig(cells_of(M[c], model == "diff")[i]))
    nkept = sum(1 for c, i, _ in tests if _sig(cells_of(M[c], model == "diff")[i]) and kept[c, i])
    rows = []
    for g, cs in ROWS:
        rows.append(group_row(g, 12))
        for c in cs:
            tds = []
            for i, x in enumerate(cells_of(M[c], model == "diff")):
                a, lo, hi, d, dlo, dhi = x
                if model != "diff" and c == "reference":
                    chance = lo <= 0.5 <= hi
                    tds.append(f'<td{" class=ns" if chance else ""}>{f3(a)}<br><span class=ci>&plusmn;{(hi - lo) / 2:.3f}</span></td>')
                    continue
                s = _sig(x)
                mark = "&deg;" if s and not kept[c, i] else ""
                style = ""
                if s:
                    bg, ink = heat(d, VMAX)
                    style = f' style="background:{bg};color:{ink}"'
                top = "" if model == "diff" else f"{f3(a)}<br>"
                dtxt = f'<span class="{"" if s else "ns"}">{f3(d, True)}{mark}</span>'
                if model == "diff":
                    tds.append(f"<td{style}>{dtxt}</td>")
                else:
                    before = ""
                    if c.startswith("A6") and d is not None and d == d:
                        b = a - d
                        before = f'<br><span class=ci{" style=color:#9b2c2c" if b < 0.5 else ""}>before {f3(b)}</span>'
                    tds.append(f"<td{style}>{top}{dtxt}{before}</td>")
            rows.append(f"<tr><td class=l>{SHORT[c]}</td>{''.join(tds)}</tr>")
    what = ("each cell: main &minus; sham on the same images" if model == "diff" else
            "each cell: AUC, and below it the change from the clean images (&Delta;)")
    note = (f"{what}. Shading: significant changes only (95% interval excludes 0), darker = larger. Grey: interval includes 0. "
            f"&deg;: significant at 95% but not after Benjamini&ndash;Hochberg control at 5% over the {len(tests)} cells of the table "
            f"({nkept} of {nsig} significant cells remain).")
    if model != "diff":
        note += (" Clean row: AUC and half-width of its 95% interval, grey when it includes 0.5. One-colour rows: computed on the "
                 "birds that have the colour; <em>before</em> = their AUC on clean images (red below 0.5). Header: prevalence.")
    return table(key, caption, head() if model != "diff" else ["Ablation"] + HEAD_HAB + ["Mean"], rows, note, "small")


def _sig(x):
    d, lo, hi = x[3], x[4], x[5]
    return d is not None and d == d and lo is not None and (lo > 0 or hi < 0)

from common import HAB, COND, ACC, ACC2, f3, pct, val_ci, cell, table, tr, figure, dot_ci_plot, load, ref

# ── Settings ─────────────────────────────────────────────────────────────────
# Section 1: how well plumage predicts habitat, clean and under ablation (regression_bootstrap.json)
D = load("regression_bootstrap.json")
CONDS = ["A1", "A2", "A7", "A5", "A4_theta0_L101", "A4_theta90_L101", "A3_h56", "A3_h16", "A3_h4", "A3_h1"]


def clean_table():
    m, s, d = D["main"]["reference"], D["sham"]["reference"], D["diff"]["reference"]
    rows = []
    for h, name in enumerate(HAB):
        rows.append(tr(name, [f"<td>{pct(D['prevalence'][h])}</td>", f"<td>{D['mean_share'][h]:.2f}</td>",
                              cell(m["auc"][h], m["auc_lo"][h], m["auc_hi"][h], null=0.5),
                              cell(s["auc"][h], s["auc_lo"][h], s["auc_hi"][h], null=0.5),
                              cell(d["diff"][h], d["diff_lo"][h], d["diff_hi"][h], sign=True)]))
    rows.append(tr("Mean (macro AUC)", ["<td></td>", "<td></td>", cell(m["macro"], m["macro_lo"], m["macro_hi"], null=0.5),
                                        cell(s["macro"], s["macro_lo"], s["macro_hi"], null=0.5),
                                        cell(d["macro"], d["macro_lo"], d["macro_hi"], sign=True)], "sum"))
    return table("t_clean", "AUC per habitat on clean images, for the two models.",
                 ["Habitat", "Present in", "Mean share", "Main", "Sham", "Main &minus; sham"], rows,
                 "Present in: share of images whose label includes the habitat. Mean share: its average share of the label "
                 "when present (low = usually a minor habitat of the bird). Grey: the interval includes 0.5 (AUC) or 0 "
                 "(difference).")


def ablation_plot():
    labels = ["Clean images"] + [COND[c] for c in CONDS]
    rows = ["reference"] + CONDS
    series = []
    for model, name, col in (("main", "Main", ACC), ("sham", "Sham", ACC2)):
        e = [D[model][r] for r in rows]
        series.append((name, col, [x["macro"] for x in e], [x["macro_lo"] for x in e], [x["macro_hi"] for x in e]))
    return figure("f_macro", dot_ci_plot(labels, series, 0.45, 0.8, "macro AUC", width=600, left=200, ref=0.5),
                  "Macro AUC (mean of the 10 habitats) on clean images and under the main ablations, with 95% family-bootstrap "
                  "intervals. Dashed: chance. A3: mean of three shuffles. Every condition, per habitat: appendix.")


def section():
    m, s, d = D["main"], D["sham"], D["diff"]
    hab = m["reference"]["auc"]
    lo_h, hi_h = min(range(10), key=lambda h: hab[h]), max(range(10), key=lambda h: hab[h])
    big = max(CONDS, key=lambda c: -m[c]["macro_delta"])
    return f"""
<section class="sec" id="s1">
<h2><span class=n>1</span>How well does plumage predict habitat?</h2>
<p class=lead>On families never seen in training, the main model reaches a macro AUC of
{val_ci(m['reference']['macro'], m['reference']['macro_lo'], m['reference']['macro_hi'])} over the ten habitats, from
{f3(hab[lo_h])} ({HAB[lo_h]}) to {f3(hab[hi_h])} ({HAB[hi_h]}).</p>
{clean_table()}
<p>On clean images the main model is slightly better than its twin trained on clean images only
({val_ci(d['reference']['macro'], d['reference']['macro_lo'], d['reference']['macro_hi'], True)}): training under ablation costs
nothing. Under ablation the two models part ({ref('f_macro')}). Without colour the main model keeps
{f3(m['A1']['macro'])} macro AUC and sham drops to {f3(s['A1']['macro'])}; without light/dark, {f3(m['A7']['macro'])} against
{f3(s['A7']['macro'])}. The largest drop of the main model comes from {COND[big].lower()} ({f3(m[big]['macro_delta'], True)}).</p>
{ablation_plot()}
<p>Habitats differ in how much they depend on each cue; the full per-habitat tables, for both models and their difference,
are in the appendix. The following sections ask which habitats the model can tell apart (2&ndash;3), whether the signal is
plumage or ancestry (5), and which cues carry it (6).</p>
<p class=concl>Plumage predicts habitat on unseen families. Training under ablation makes the model far more robust to the
loss of any single cue, at no cost on clean images.</p>
</section>"""

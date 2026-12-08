from common import GRP, COND, f3, val_ci, cell, table, tr, group_row, heat, load, ref

# ── Settings ─────────────────────────────────────────────────────────────────
# Section: which visual cues carry the signal? (group_ovr_ablation_*.json, hist_compare.json)
GO = load("group_ovr_ablation_main.json")
GP = load("group_ovr_ablation_presence.json")
HC = load("hist_compare.json")
BLOCKS = [("Colour", ["A1", "A6_dark_brown", "A6_light_brown", "A6_green", "A6_yellow", "A6_rufous", "A6_red", "A6_blue",
                      "A6_purple"]),
          ("Lightness", ["A7", "A2"]),
          ("Fine detail", ["A4_theta0_L17", "A4_theta0_L41", "A4_theta0_L101", "A4_theta90_L17", "A4_theta90_L41",
                           "A4_theta90_L101", "A5"]),
          ("Spatial structure (mean of 3 shuffles)", ["A3_h56", "A3_h16", "A3_h4", "A3_h1"])]
LEV = [("habitats", "10 habitats"), ("groups", "5 groups"), ("pairs", "10 pairs")]
VMAX = 0.15


def go(model, c):
    return GO[model][c]


def dcell(v, lo, hi):
    s = lo is not None and (hi < 0 or lo > 0)
    if v is None or v != v:
        return '<td class="na">&ndash;</td>'
    if not s:
        return f"<td class=ns>{f3(v, True)}</td>"
    bg, ink = heat(v, VMAX, (155, 44, 44) if v < 0 else (31, 78, 121))
    return f'<td style="background:{bg};color:{ink}">{f3(v, True)}</td>'


def ablation_table():
    rows = [tr("Clean images: AUC", [f"<td>{f3(a)}</td>" for a in go("main", "reference")["auc"]]
               + [f"<td>{f3(go('main', 'reference')['mean'])}</td>"], "sum")]
    for name, cs in BLOCKS:
        rows.append(group_row(name, 7))
        for c in cs:
            e = go("main", c)
            rows.append(tr(COND[c], [dcell(d, lo, hi) for d, lo, hi in zip(e["delta"], e["dlo"], e["dhi"])]
                           + [dcell(e["mean_delta"], *e["mean_ci"])]))
    return table("t_cues", "Change in group AUC (each group's birds against all others) when one kind of information is "
                 "removed (main model).", ["Information removed"] + GRP + ["Mean"], rows,
                 "Shading: significant change (95% family-bootstrap interval excludes 0), red = loss, darker = larger. Grey: "
                 "not significant. One-colour rows: only the birds that have the colour, against the same birds on clean "
                 "images.", "small")


def source_table():
    S = HC["sources"]
    rows = []
    for k, lab, what in [("hist_ab", "Colour distribution", "colour histogram of the crops"),
                         ("hist_L", "Lightness distribution", "lightness histogram of the crops"),
                         ("hist_all", "Colour and lightness distributions", "full histogram of the crops"),
                         ("main_h1", "Colour and lightness distributions",
                          "network on shuffled pixels (A3 h1): the same information as the full histogram"),
                         ("main_A2", "Light/dark pattern", "network on A2 images (greyscale, same lightness for every bird)"),
                         ("main_clean", "Everything", "network on clean images")]:
        rows.append(tr(f"{lab}<br><span class=ci>{what}</span>",
                       [cell(S[k][lv]["mean"], *S[k][lv]["mean_ci"], null=0.5) for lv, _ in LEV]))
    return table("t_sources", "What each source of information carries on its own: mean AUC at three levels.",
                 ["Information available"] + [n for _, n in LEV], rows,
                 "Histogram models: a small network that sees only the colour and lightness values of the 16 crops the model "
                 "sees, not their arrangement (trained on the same family folds). The network on shuffled pixels sees the same "
                 "values as the full histogram: if it scores lower, it fails on shuffled images; if not, nothing is lost but "
                 "the arrangement. 95% family-bootstrap intervals.")


def profile_table():
    D, S = HC["diffs"], HC["sources"]
    ref_auc = go("main", "reference")["auc"]
    rows = []
    for g, name in enumerate(GRP):
        cells = [f"<td>{f3(ref_auc[g])}</td>"]
        for c in ("A1", "A7", "A2", "A4_theta90_L101", "A3_h1"):
            e = go("main", c)
            cells.append(dcell(e["delta"][g], e["dlo"][g], e["dhi"][g]))
        cells += [cell(S["hist_ab"]["groups"]["auc"][g], S["hist_ab"]["groups"]["lo"][g], S["hist_ab"]["groups"]["hi"][g], null=0.5),
                  cell(S["hist_L"]["groups"]["auc"][g], S["hist_L"]["groups"]["lo"][g], S["hist_L"]["groups"]["hi"][g], null=0.5),
                  cell(D["main_clean - hist_all"]["groups"]["delta"][g], D["main_clean - hist_all"]["groups"]["lo"][g],
                       D["main_clean - hist_all"]["groups"]["hi"][g], sign=True)]
        rows.append(tr(name, cells))
    return table("t_profile", "Group by group: what removing a cue costs the main model, and what the colour and lightness "
                 "distributions carry on their own.", ["Group", "Clean AUC", "Colour removed", "Light/dark removed",
                                                       "Greyscale, std. lightness", "Blur across, 101 px",
                                                       "Pixels shuffled",
                                                       "Colour distr. alone", "Lightness distr. alone", "Arrange&shy;ment adds at most"],
                 rows, "Changes as in the table of all ablations (pixels shuffled: mean of the 3 shuffles). Distributions alone: group AUC of the histogram models. "
                 "Arrangement: network on clean images minus the full histogram model.", "small prof")


def profile_text():
    # which group leans most on colour, which least, and where the arrangement adds most (from the numbers)
    S, D = HC["sources"], HC["diffs"]
    ab, L = S["hist_ab"]["groups"]["auc"], S["hist_L"]["groups"]["auc"]
    arr = D["main_clean - hist_all"]["groups"]["delta"]
    lead = [a - b for a, b in zip(ab, L)]
    g_col, g_lig = max(range(5), key=lambda g: lead[g]), min(range(5), key=lambda g: lead[g])
    g_arr, g_arr_lo = max(range(5), key=lambda g: arr[g]), min(range(5), key=lambda g: arr[g])
    g_weak = min(range(5), key=lambda g: ab[g] + L[g])
    a7 = go("main", "A7")["delta"]
    g_a7 = max(range(5), key=lambda g: a7[g])
    h1 = go("main", "A3_h1")["delta"]
    g_h1, g_h1_lo = min(range(5), key=lambda g: h1[g]), max(range(5), key=lambda g: h1[g])
    return f"""<p>The groups differ ({ref('t_profile')}). The colour distribution leads the lightness distribution most for
{GRP[g_col]} ({f3(ab[g_col])} against {f3(L[g_col])}), and lightness leads most for {GRP[g_lig]} ({f3(L[g_lig])} against
{f3(ab[g_lig])}). Removing all light/dark costs {GRP[g_a7]} least ({f3(a7[g_a7], True)}). The two distributions say least about
{GRP[g_weak]} ({f3(ab[g_weak])} and {f3(L[g_weak])}); the arrangement adds most for {GRP[g_arr]}
({f3(arr[g_arr], True)}) and least for {GRP[g_arr_lo]} ({f3(arr[g_arr_lo], True)}). Shuffling the pixels, which removes the
arrangement, costs {GRP[g_h1]} most ({f3(h1[g_h1], True)}) and {GRP[g_h1_lo]} least ({f3(h1[g_h1_lo], True)}){
', the same two groups' if (g_h1, g_h1_lo) == (g_arr, g_arr_lo) else ''}.</p>
"""


def section():
    m = lambda c: go("main", c)["mean_delta"]  # noqa: E731
    s = lambda c: go("sham", c)["mean_delta"]  # noqa: E731
    mi = lambda c: val_ci(go("main", c)["mean_delta"], *go("main", c)["mean_ci"], True)  # noqa: E731
    S, D = HC["sources"], HC["diffs"]
    sv = lambda k, lv="pairs": f3(S[k][lv]["mean"])  # noqa: E731
    dv = lambda k, lv="pairs": val_ci(D[k][lv]["mean"], *D[k][lv]["mean_ci"], True)  # noqa: E731
    gp = lambda c: GP["main"][c]["mean_delta"]  # noqa: E731
    sea, wet = GRP.index("Sea"), GRP.index("Wetlands")
    a1, a7 = go("main", "A1"), go("main", "A7")
    a7_sea_ns = a7["dlo"][sea] <= 0 <= a7["dhi"][sea]
    return f"""
<section class="sec" id="s6">
<h2><span class=n>6</span>Which visual cues carry the signal?</h2>
<p class=lead>Each ablation removes one kind of information from the images; the drop in AUC measures how much the
recognition of each group depended on it. This section uses the five groups of section 2: the group AUC compares each group's
birds (main group) with all other birds, scored by the model's total output for the group's habitats.</p>
<p>The two models answer different questions. The sham model never saw an ablated image, so its drop shows what a normally
trained model relies on. The main model was trained with every ablation and could learn to use other cues when one is missing:
its drop shows information the remaining cues cannot replace. A cue with a large sham drop and a small main drop is used but
redundant.</p>
{ablation_table()}
<h3>Colour, lightness and fine detail</h3>
<p><em>Colour.</em> Removing all colour (A1) costs the main model {mi('A1')} group AUC, against {f3(s('A1'), True)} for sham.
Among single colours, the browns matter most (dark brown {f3(m('A6_dark_brown'), True)}, light brown
{f3(m('A6_light_brown'), True)}): they are on almost every bird. Removing blue <em>raises</em> the AUC of the birds that carry it
({f3(m('A6_blue'), True)}); these birds start from a low clean AUC, so part of this is a return towards chance.</p>
<p><em>Lightness.</em> Removing all light/dark while keeping colour (A7) costs {mi('A7')}, mostly between land groups: for Sea
the change is {f3(a7['delta'][sea], True)}{' (not significant)' if a7_sea_ns else ''}, against {f3(a1['delta'][sea], True)}
without colour. Removing colour and each bird's lightness level and contrast together (A2, which leaves only the grey
light/dark pattern) costs {mi('A2')}, more than colour alone. Sham loses {f3(s('A7'), True)} and {f3(s('A2'), True)}.</p>
<p><em>Fine detail.</em> The main model barely needs it: the strongest blur costs {f3(m('A4_theta0_L101'), True)} along the body
and {f3(m('A4_theta90_L101'), True)} across it, the spectral slope {f3(m('A5'), True)}. Sham loses {f3(s('A4_theta0_L101'), True)}
and {f3(s('A5'), True)}. Wetlands is the group most hurt by blur
({f3(go('main', 'A4_theta90_L101')['delta'][wet], True)} across the body at 101 px).</p>
<p>In {ref('t_cues')} each bird belongs to one group, its main one. As a check, the group AUCs were also computed with each
bird counted in every group whose habitats it uses, even a little. The costs are similar and rank the ablations the same way:
colour removed {f3(gp('A1'), True)} (main group: {f3(m('A1'), True)}), greyscale {f3(gp('A2'), True)} ({f3(m('A2'), True)}),
pixels shuffled {f3(gp('A3_h1'), True)} ({f3(m('A3_h1'), True)}).</p>
<h3>Spatial structure, and what the histograms carry</h3>
<p>Block shuffling (A3) cuts each crop into blocks of h &times; h pixels and shuffles them: h&nbsp;=&nbsp;1 shuffles single
pixels and keeps only the set of pixel values. For the main model, the cost is {mi('A3_h1')} for pixels, {f3(m('A3_h4'), True)}
for 4-px blocks, {f3(m('A3_h16'), True)} and {f3(m('A3_h56'), True)} for 16 and 56 px; sham loses {f3(s('A3_h1'), True)} on
shuffled pixels. Such a drop has two possible causes: the arrangement of the pixels carried information, or the network
reads shuffled images badly, since they look like nothing it was pretrained on.</p>
<p>To tell them apart, a small model is trained on the colour and lightness histograms of exactly the 16 crops the network
sees: what pixel shuffling keeps, with no arrangement at all ({ref('t_sources')}). Restricted to the lightness or the colour
values, it measures each distribution alone. Conversely, A2 images keep nothing but the arrangement of light and dark, so the
network on A2 measures the pattern alone.</p>
{source_table()}
<p>Each source carries information on its own (mean pair AUC): the colour distribution {sv('hist_ab')}, the lightness
distribution {sv('hist_L')}, the grey light/dark pattern {sv('main_A2')}; the network on clean images, which has all of them, {sv('main_clean')}. They overlap
heavily, which is why removing any one costs the main model relatively little. The arrangement adds at most
{dv('main_clean - hist_all')} on top of the two distributions. On the A2 crops, whose histograms carry almost nothing
({sv('hist_A2')}), the network still reaches {sv('main_A2')}: what it reads there is the arrangement.</p>
<p>On shuffled pixels the network reaches {sv('main_h1')}, against {sv('hist_all')} for the histogram model that reads exactly
the same information ({ref('t_sources')}; paired difference {dv('main_h1 - hist_all')}). {'So part of the A3&nbsp;h1 drop is the network failing on shuffled images, not lost information.' if D['main_h1 - hist_all']['pairs']['mean_ci'][1] < 0 else 'So the main model reads shuffled images about as well as the histogram model: the A3&nbsp;h1 drop is lost information (the arrangement), not the network failing.' if D['main_h1 - hist_all']['pairs']['mean_ci'][0] <= 0 else 'The main model even reads shuffled images slightly better than the histogram model: the A3&nbsp;h1 drop is lost arrangement, not the network failing.'}</p>
<h3>Does each group rely on different cues?</h3>
{profile_table()}
{profile_text()}
<p class=concl>For the main model no single cue is indispensable: colour, the lightness distribution and the light/dark
pattern each carry habitat information and largely overlap. A normally trained model relies on colour and lightness much more
than it needs to. The spatial arrangement is informative on its own and adds a bounded amount on top of colour and
lightness.</p>
</section>"""

import os

import numpy as np

from common import RES, GRP, COND, f3, val_ci, cell, table, tr, group_row, heat, load, ref

# ── Settings ─────────────────────────────────────────────────────────────────
# Section: view and sex (sex_groups.json, viewsex_groups.json, dimorph_robust.json, ablation_subsets_groups.json/.npz,
# spatial_subsets.json/.npz)
SG = load("sex_groups.json")
VS = load("viewsex_groups.json")
DR = load("dimorph_robust.json")
AS = load("ablation_subsets_groups.json")
ASB = np.load(os.path.join(RES, "ablation_subsets_groups.npz"))
SS = load("spatial_subsets.json")
SSB = np.load(os.path.join(RES, "spatial_subsets.npz"))
CUES = ["A1", "A6_dark_brown", "A6_light_brown", "A6_green", "A7", "A2", "spatial", "A4_theta90_L101", "A5"]
LAB = dict(COND, spatial="Spatial arrangement, upper bound")


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


def boot(s, c):
    return SSB[f"{s}|all"] if c == "spatial" else ASB[f"{s}|{c}"]


def point(s, c):
    return SS["rows"][s]["cost_all"] if c == "spatial" else AS["rows"][s][c]["mean_delta"]


def dcell(v, b, contrast=False):
    lo, hi = ci(b)
    if v is None or v != v:
        return '<td class="na">&ndash;</td>'
    if lo <= 0 <= hi:
        return f"<td class=ns>{f3(v, True)}</td>"
    if not contrast:
        return f"<td>{f3(v, True)}</td>"
    bg, ink = heat(v, 0.04, (155, 44, 44) if v < 0 else (31, 78, 121))
    return f'<td style="background:{bg};color:{ink}">{f3(v, True)}</td>'


def cue_table(key, caption, cols, contrasts, note):
    rows = [tr("Clean images: mean group AUC", [f"<td>{f3(AS['rows'][s]['reference']['mean'])}</td>" for s, _ in cols]
               + ["<td></td>"] * len(contrasts), "sum"), group_row("Change in mean group AUC when the cue is removed",
                                                                   1 + len(cols) + len(contrasts))]
    for c in CUES:
        cells = [dcell(point(s, c), boot(s, c)) for s, _ in cols]
        for a, b, _ in contrasts:
            cells.append(dcell(point(a, c) - point(b, c), boot(a, c) - boot(b, c), True))
        rows.append(tr(LAB[c], cells))
    return table(key, caption, ["Information removed"] + [n for _, n in cols] + [n for *_, n in contrasts], rows, note, "small")


def view_table():
    m = SG["main"]
    rows = []
    for g, name in enumerate(GRP):
        cells = [f"<td>{f3(m['rows'][v]['auc'][g])}</td>" for v in ("Back", "Belly", "Side", "3 views")]
        for k in ("Belly - Back", "Side - Back", "3 views - Back"):
            d = m["diffs"][k]
            cells.append(cell(d["delta"][g], d["lo"][g], d["hi"][g], sign=True))
        rows.append(tr(name, cells))
    cells = [f"<td>{f3(m['rows'][v]['mean'])}</td>" for v in ("Back", "Belly", "Side", "3 views")]
    cells += [cell(m["diffs"][k]["mean"], *m["diffs"][k]["mean_ci"], sign=True) for k in ("Belly - Back", "Side - Back", "3 views - Back")]
    rows.append(tr("Mean", cells, "sum"))
    return table("t_views", "Group AUC by view on the same specimens (main model, clean images).",
                 ["Group", "Back", "Belly", "Side", "3 views", "Belly &minus; back", "Side &minus; back", "3 views &minus; back"],
                 rows, "3 views: the three predicted share vectors of a specimen averaged. Differences paired over the same "
                 "family resamples; grey: interval includes 0.")


def sex_table():
    rows = []
    cuts = DR["all"]["cuts"]
    rng = {"low": f"&lt; {cuts[0]:.2f}", "mid": f"{cuts[0]:.2f}&ndash;{cuts[1]:.2f}", "high": f"&gt; {cuts[1]:.2f}"}
    for k, lab in (("F - M", "All species"), ("low: F - M", "Least dimorphic third"), ("mid: F - M", "Middle third"),
                   ("high: F - M", "Most dimorphic third"), ("trend high - low", "Most &minus; least dimorphic")):
        t = k.split(":")[0]
        cells = [f"<td>{rng.get(t, '')}</td>"]
        cells += [cell(SG[m]["diffs"][k]["mean"], *SG[m]["diffs"][k]["mean_ci"], sign=True) for m in ("main", "sham")]
        rows.append(tr(lab, cells, "sum" if k.startswith("trend") else ""))
    return table("t_sex", "Female minus male mean group AUC (clean images, species with both sexes), overall and by tertile of "
                 "sexual dimorphism.", ["Species", "Dimorphism index", "Main", "Sham"], rows,
                 "Dimorphism index: how much more males and females differ from each other than birds of the same sex (DreamSim "
                 "distance between whole specimen images, back and belly). Grey: interval includes 0.")


def section():
    m = SG["main"]
    d = lambda k, mod="main": val_ci(SG[mod]["diffs"][k]["mean"], *SG[mod]["diffs"][k]["mean_ci"], True)  # noqa: E731
    bb = m["diffs"]["Belly - Back"]
    sea = GRP.index("Sea")
    vsd = VS["main"]["diffs"]
    rob = DR["robust"]
    vt, st = view_table(), sex_table()
    views = cue_table("t_cue_views", "Does the source of the signal change with view or sex? Change in mean group AUC per view "
                      "(all images) and sex (species with both sexes), main model.",
                      [("Back", "Back"), ("Belly", "Belly"), ("Side", "Side"), ("M", "Male"), ("F", "Female")],
                      [("Belly", "Back", "Belly &minus; back"), ("Side", "Back", "Side &minus; back"), ("F", "M", "Female &minus; male")],
                      "Spatial arrangement: the histogram model minus the network on clean images (upper bound of what the "
                      "arrangement adds, section 6); shuffling is not used here. Contrasts: shaded when the paired interval "
                      "excludes 0 (red: larger loss in the first subset). Grey: interval includes 0.")
    dim = cue_table("t_cue_dim", "Do ablations act differently on dimorphic species? Change in mean group AUC for males and "
                    "females of the least and most dimorphic thirds of species (main model, three views).",
                    [("low_M", "Low: male"), ("low_F", "Low: female"), ("high_M", "High: male"), ("high_F", "High: female")],
                    [("high_M", "low_M", "Male: high &minus; low"), ("high_F", "low_F", "Female: high &minus; low"),
                     ("high_F", "high_M", "High: female &minus; male")],
                    "As in the previous table. Low and high: least and most dimorphic thirds of species.")
    return f"""
<section class="sec" id="s8">
<h2><span class=n>8</span>Does the view or the sex of the bird matter?</h2>
<p class=lead>Every specimen was photographed from the back, the belly and the side, and most species have males and females.
This section asks whether the prediction, and the cues it relies on, depend on the view and on the sex. The group AUCs of
section 6 are computed on subsets of the same predictions; nothing is retrained.</p>
<h3>Views</h3>
{vt}
<p>The side is close to the back ({d('Side - Back')}); the belly is worse on average ({d('Belly - Back')}), but not for every group: it is
worse for the land groups and better for Sea ({f3(bb['delta'][sea], True)}). The views are partly complementary: averaging the
three predictions beats every single view ({d('3 views - Back')} over the back, {d('3 views - Belly')} over the belly).</p>
<h3>Sex and sexual dimorphism</h3>
<p>Only species with both male and female images are used, so both sides hold the same species with the same labels. Females
are predicted slightly better: {d('F - M')}. The difference is small next to the differences between views, and it holds in
every view (back {f3(vsd['Back: F - M']['mean'], True)}, belly {f3(vsd['Belly: F - M']['mean'], True)}, side
{f3(vsd['Side: F - M']['mean'], True)}).</p>
{st}
<p>The female advantage lies entirely in dimorphic species: zero in the least dimorphic third ({d('low: F - M')}) and
{d('high: F - M')} in the most dimorphic one ({ref('t_sex')}). Where the sexes look alike they are equally informative; where
males differ, their plumage tells less about habitat. The result holds when only species with at least
{DR['min_per_sex']} images of each sex are kept ({val_ci(rob['gap']['high']['mean'], *rob['gap']['high']['mean_ci'], True)} in the
most dimorphic third, {DR['robust']['n_species']:,} species).</p>
<h3>Do the cues change with view, sex or dimorphism?</h3>
<p>Section 6 is repeated within each subset ({ref('t_cue_views')}, {ref('t_cue_dim')}). Shuffling is left out: section 6 measures
the arrangement with the histogram model instead.</p>
{views}
{dim}
<p>The differences between subsets are small next to the costs themselves, and most contrasts include 0. Males and females
are read from the same cues: the female advantage does not come from a different cue but from the same cues being more
informative in females.</p>
<p class=concl>The view changes which groups are recognized more than how well: the back is better for the land groups, the
belly for the sea, and the views complement each other. Females are predicted slightly better, only in sexually dimorphic
species, from the same cues as males.</p>
</section>"""

from common import cell, f3, pct, table, tr, group_row, load, val_ci, folds_txt

# ── Settings ─────────────────────────────────────────────────────────────────
# Section 0: the sham model trained on AOH labels against the PHA sham model, clean images (aoh_check.json)
O = load("aoh_check.json")
FOLDS_TXT = folds_txt(O["folds"])
A, D, L = O["auc"], O["diff"], O["labels"]
LEV = [("habitats", "10 habitats"), ("groups", "5 groups, one vs. rest"), ("pairs", "10 group pairs")]
H = O["habitats"].index
NER, MI, ROC, ART = H("Neritic;Deep Ocean Floor"), H("Marine Intertidal"), H("Rocky Areas/Caves"), H("Artificial - Terrestrial")
FS = O["pairs"].index("Forest vs. Savanna/Shrub/Artificial")
G = O["groups"].index


def d(key, lv, i=None):
    r = D[key][lv]
    v, c = (r["mean"], r["mean_ci"]) if i is None else (r["delta"][i], r["ci"][i])
    return val_ci(v, c[0], c[1], True)


def a(key, lv, i):
    return f3(A[key][lv]["auc"][i])


def section():
    rows = []
    for k, lab in [("aoh|aoh", "AOH model, AOH labels"), ("sham|pha", "PHA model, PHA labels"),
                   ("sham|aoh", "PHA model, AOH labels"), ("aoh|pha", "AOH model, PHA labels"),
                   ("main|pha", "Main model, PHA labels (reference)")]:
        rows.append(tr(lab, [cell(A[k][lv]["mean"], *A[k][lv]["mean_ci"], test=False) for lv, _ in LEV]))
    rows.append(group_row("Paired differences, AOH &minus; PHA model", 4))
    for k, lab in [("aoh|aoh - sham|pha", "Each on its own labels"), ("aoh|aoh - sham|aoh", "Both on AOH labels"),
                   ("aoh|pha - sham|pha", "Both on PHA labels")]:
        rows.append(tr(lab, [cell(D[k][lv]["mean"], *D[k][lv]["mean_ci"], sign=True) for lv, _ in LEV]))
    tab = table("t_aoh", f"Mean AUC on clean images, {FOLDS_TXT} ({O['n_img']:,} images, {O['n_fam']} families), and paired "
                "differences between the two sham models.", ["Model and labels"] + [n for _, n in LEV], rows,
                "Small grey numbers: 95% family-bootstrap interval. Grey differences: the interval includes 0.")
    return f"""
<section class="sec" id="s0">
<h2><span class=n>0</span>Do other habitat labels change the results?</h2>
<p class=lead>All other sections use the habitat labels described in the methods (here <em>PHA</em>). A second set of labels,
built from area-of-habitat maps (<em>AOH</em>, Jung level&nbsp;1), gives the same ten classes for the same birds with different
shares. A sham model was trained on the AOH labels with the same architecture, crops, folds and schedule, and is compared here
with the PHA sham model on clean images.</p>
<p>The comparison uses {FOLDS_TXT}, on the images that have both labels.
Every model is scored on both label sets, per habitat, per group and per group pair; AUCs compare images of the same fold, and
the 95% intervals come from the same 500 family resamples for every model, so differences are paired. The two label sets give
the same main group for {pct(L['same_main_group'])} of the images, and on average {pct(L['mean_abs_diff_habitat_share'])} of a
bird's habitat share moves to other classes.</p>
{tab}
<p>Scored on the same labels, the AOH model is at most slightly below the PHA model: {d('aoh|aoh - sham|aoh', 'habitats')} on AOH
labels and {d('aoh|pha - sham|pha', 'habitats')} on PHA labels in mean habitat AUC, {d('aoh|aoh - sham|aoh', 'groups')} and
{d('aoh|pha - sham|pha', 'groups')} in mean group AUC. The gap comes from Forest and Sav/Shrub as groups
({d('aoh|aoh - sham|aoh', 'groups', G('Forest'))} and {d('aoh|aoh - sham|aoh', 'groups', G('Savanna/Shrub/Artificial'))} on AOH
labels); the only larger difference is Marine Intertidal on PHA labels ({d('aoh|pha - sham|pha', 'habitats', MI)}).</p>
<p>Each on its own labels, the habitat and pair AUCs are at the same level; only the group AUC is lower with AOH labels
({d('aoh|aoh - sham|pha', 'groups')}), through the boundary between Forest and Sav/Shrub
(pair {d('aoh|aoh - sham|pha', 'pairs', FS)}). This comes from the labels rather than the model: the PHA model also scores that
pair lower on AOH labels ({a('sham|aoh', 'pairs', FS)} against {a('sham|pha', 'pairs', FS)}). In the same way, Neritic is
detected better with AOH labels ({d('aoh|aoh - sham|pha', 'habitats', NER)}) and Rocky Areas worse
({d('aoh|aoh - sham|pha', 'habitats', ROC)}), while on the same labels the two models agree for both. Only a sham model was trained on AOH labels, so the ablations are not repeated
with them.</p>
<p class=concl>Using AOH instead of PHA labels does not change how well plumage predicts habitat. The two sources disagree for
about one bird in eight on the main group; this moves a few habitats, but not the overall level.</p>
</section>"""

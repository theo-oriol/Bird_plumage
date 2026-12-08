import csv
import os
import statistics

from common import RES, HAB, f3, val_ci, cell, table, tr, load, ref

# ── Settings ─────────────────────────────────────────────────────────────────
# Section: plumage or ancestry? (ancestry_check.csv/json, order_probe.csv/json)
AN = list(csv.DictReader(open(os.path.join(RES, "ancestry_check.csv"))))
AJ = load("ancestry_check.json")
OP = list(csv.DictReader(open(os.path.join(RES, "order_probe.csv"))))
MIN_IMG = 100  # orders with fewer images: a classifier trained on one small family cannot learn them
GSHORT = {"Savanna/Shrub/Artificial": "Sav/Shrub"}


def fl(r, k):
    return float(r[k]) if r.get(k) not in (None, "", "nan") else None


def c(r, k, null=0.5):
    return cell(fl(r, k), fl(r, k + "_lo"), fl(r, k + "_hi"), null=null)


def ancestry_table():
    rows = []
    for h, r in zip(HAB, AN):
        rows.append(tr(h, [c(r, "model"), c(r, "order_baseline"), c(r, "model_within_order"), c(r, "model_within_family"),
                           f"<td>{r['families_with_contrast']}</td>"]))
    m = AJ["macro"]
    rows.append(tr("Mean of the 10", [cell(m[k]["auc"], m[k]["lo"], m[k]["hi"], null=0.5) for k in
                                       ("model_all", "order_baseline_all", "model_within_order_all", "model_within_family_all")]
                   + ["<td></td>"], "sum"))
    return table("t_ancestry", "AUC per habitat: the model, the order alone, and the model when birds are compared only within "
                 "their order or their family (main model, clean images).",
                 ["Habitat", "Model", "Order alone", "Model, within orders", "Model, within families", "Families with both"],
                 rows, "Order alone: each bird gets the mean label of the training birds of its order (no image). Within orders "
                 "or families: only pairs of birds of the same order or family are compared. Families with both: families that "
                 "have users and non-users of the habitat. Grey: the interval includes 0.5.")


def order_table():
    R = [r for r in OP if int(r["n_img"]) >= MIN_IMG]
    rows = [tr(r["order"].capitalize(), [f"<td>{r['n_fam']}</td>", f"<td>{int(r['n_img']):,}</td>",
                                          f"<td>{GSHORT.get(r['main_group'], r['main_group'])} <span class=ci>"
                                          f"{100 * float(r['main_group_share']):.0f}%</span></td>",
                                          c(r, "auc"), c(r, "auc_same_group"), c(r, "auc_among_sea")]) for r in R]
    small = [r["order"].capitalize() for r in OP if int(r["n_img"]) < MIN_IMG]
    return table("t_order", "Can a bird's order be read from the model's features? A classifier that never saw the order's "
                 "test families gives every bird a probability of belonging to the order. Each AUC is how often a bird of the "
                 "order gets a higher probability than a bird of another order (0.5: order not recognized; 1: always), with "
                 "the other bird drawn from three sets.",
                 ["Order", "Families", "Images", "Main group", "vs. all other birds", "vs. same habitat group",
                  "vs. other Sea birds"], rows,
                 "Main group: the order's most common main habitat group, and the share of its images in it. "
                 "<em>vs. all other birds</em>: any other bird; a high AUC can come from habitat alone, since an order's birds "
                 "look like the habitat they live in. <em>vs. same habitat group</em>: a bird of the order is compared only "
                 "with birds of other orders that have the same main group as itself, so looking like a habitat no longer helps; "
                 "an AUC above 0.5 means the features carry something of the order itself. <em>vs. other Sea birds</em>: the "
                 "same within Sea birds, where habitat and lineage are most tied (orders with at least 30 Sea birds from 2 "
                 "families). Grey: the 95% interval includes 0.5; &ndash;: not tested. Not shown: orders under "
                 f"{MIN_IMG} images ({', '.join(small) or 'none'}).", "small")


def section():
    m = AJ["macro"]
    A = {h: r for h, r in zip(HAB, AN)}
    land = ["Forest", "Savanna", "Shrubland", "Grassland", "Desert", "Rocky Areas"]
    keep = [h for h in land if fl(A[h], "model_within_order") >= fl(A[h], "model") - 0.02]
    fam_ok = [h for h in land if fl(A[h], "model_within_family_lo") > 0.5]
    R = [r for r in OP if int(r["n_img"]) >= MIN_IMG]
    same = [r for r in R if fl(r, "auc_same_group") is not None]
    n_same = sum(fl(r, "auc_same_group_lo") > 0.5 for r in same)
    seaR = [r for r in R if fl(r, "auc_among_sea") is not None]
    n_sea = sum(fl(r, "auc_among_sea_lo") > 0.5 for r in seaR)
    fmt = lambda h, k: f3(fl(A[h], k))  # noqa: E731
    return f"""
<section class="sec" id="s5">
<h2><span class=n>5</span>Plumage or ancestry?</h2>
<p class=lead>Related species tend to share both their plumage and their habitat. A model can therefore score well by
recognizing lineages that tend to live in a habitat, without reading anything in the plumage that is linked to the habitat
itself. Families are held out of training, so the model never sees a family it is tested on; but orders are shared across
folds.</p>
<h3>How much does the order explain?</h3>
<p>Two comparisons ({ref('t_ancestry')}). The <em>order alone</em> gives each held-out bird the mean habitat label of the
training birds of its order: what ancestry above the family gives without any image. The <em>within-lineage</em> AUC compares
only birds of the same order, or of the same family, and so removes everything that differs between lineages.</p>
{ancestry_table()}
<p>The image adds much more than the order: {val_ci(m['model_all']['auc'], m['model_all']['lo'], m['model_all']['hi'])} against
{val_ci(m['order_baseline_all']['auc'], m['order_baseline_all']['lo'], m['order_baseline_all']['hi'])} for the order alone. On land
the order alone is weak and the model keeps its AUC within orders ({len(keep)} of {len(land)} land habitats lose less than 0.02,
e.g. Forest {fmt('Forest', 'model')} &rarr; {fmt('Forest', 'model_within_order')}); within families it stays above chance for
{len(fam_ok)} of them (Forest {fmt('Forest', 'model_within_family')}).</p>
<p>At sea and in wetlands it is different. For Neritic and Marine Intertidal the order alone already gives
{fmt('Neritic', 'order_baseline')} and {fmt('Marine Intertidal', 'order_baseline')}, and the model drops to
{fmt('Neritic', 'model_within_order')} and {fmt('Marine Intertidal', 'model_within_order')} within orders and to
{fmt('Neritic', 'model_within_family')} and {fmt('Marine Intertidal', 'model_within_family')} within families; for Wetlands the
order alone ({fmt('Wetlands', 'order_baseline')}) is close to the model ({fmt('Wetlands', 'model')}). These habitats are
concentrated in a few lineages, so habitat and ancestry are confounded there: this analysis cannot tell whether the model reads
plumage traits these lineages share because of the habitat, or recognizes the lineages themselves.</p>
<h3>Do the model's features recognize the order?</h3>
<p>If the features the habitat heads read encode the order, a simple classifier trained on them should tell orders apart,
also among birds of the same habitat. A logistic regression predicts the order from the 384 values of the bag feature (each
image with the model of its fold), trained and tested in five splits by family, the families of an order always in different
splits: it predicts the order of families it has never seen. An order is scored by the AUC of its probability: how often a
bird of the order gets a higher probability than a bird of another order ({ref('t_order')}).</p>
<p>The choice of that other bird is what matters. Against all other birds, an order can be recognized only because its birds
look like their habitat: the features are trained to show habitat, so an order that lives mostly at sea stands out from
forest birds whatever its lineage. The second column removes this: each bird of the order is compared only with birds of
other orders that share its main habitat group, so both look like the same habitat and only the order can separate them.
The third column asks the same within Sea birds, where habitat and lineage are most tied. The first column therefore mixes
order and habitat; the second and third isolate the order.</p>
{order_table()}
<p>Among birds of their own habitat group, {n_same} of {len(same)} orders are recognized above chance (median AUC
{f3(statistics.median(fl(r, 'auc_same_group') for r in same))}): the features carry order information beyond the habitat. Among
Sea birds, {n_sea} of the {len(seaR)} orders tested {'is' if n_sea == 1 else 'are'} told from the others. Most orders have few
families, so the intervals are wide and depend on which families are trained together. That the features carry order
information does not show that the habitat heads use it.</p>
<p class=concl>On land, the plumage signal is not explained by ancestry above the family: the model keeps its AUC within
orders and stays above chance within families. For the sea habitats and Wetlands, habitat and lineage are confounded, and the
features do carry order information; separating the two needs a phylogenetic analysis.</p>
</section>"""

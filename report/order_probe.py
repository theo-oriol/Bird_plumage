import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from paths import PROJECT_ROOT
from svlib import BASE, SP, B, GN, GROUPS, bootstrap_counts, make_sauc, make_wauc, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Do the main model's features encode the bird's order? A linear probe on the bag feature (what the
# habitat heads read) predicts the order from the held-out images of the three folds (each with the
# features of its own fold's model), with the families of the probe's test split held out: the order of
# a family the probe has never seen. Only orders with at least MIN_FAM families. Per order: one-vs-rest AUC (pairs within
# a fold, family bootstrap), against the birds of the same main habitat group only (pairs within the same
# fold and group: what is left once "looks like its habitat" is removed), and among Sea birds only.
MODEL = "main"
MIN_FAM = 2
INNER = 5
ORDER = json.load(open(f"{PROJECT_ROOT}/data/family_order.json"))

# ── Probe ────────────────────────────────────────────────────────────────────
# argv[1] == 'auc': reuse the saved predictions (order_probe_pred.npz) instead of fitting again
if sys.argv[1:] != ["auc"]:
    # the three folds pooled (features standardized within each fold's model) so that an order has enough
    # families; AUCs only compare images of the same fold, i.e. features of the same model
    Xs, fams_, Hs, folds_ = [], [], [], []
    for k in range(3):
        z = np.load(f"{BASE}/{MODEL}_fold{k}/eval/features/eval.npz", allow_pickle=True)
        Xs.append(StandardScaler().fit_transform(z["bag_feature"].astype(np.float64)))
        fams_.append(z["family"])
        Hs.append(z["habitat"].astype(np.float64))
        folds_.append(np.full(len(z["family"]), k))
    X, fam, H, fold = np.concatenate(Xs), np.concatenate(fams_), np.concatenate(Hs), np.concatenate(folds_)
    order = np.array([ORDER[f.lower()] for f in fam])
    nfam = pd.Series(fam).groupby(order).nunique()
    keep = np.isin(order, nfam[nfam >= MIN_FAM].index)
    X, fam, H, order, fold = X[keep], fam[keep], H[keep], order[keep], fold[keep]
    classes = sorted(set(order))
    P = np.zeros((len(X), len(classes)))
    # families dealt to the splits order by order (shuffled, round robin), so that the families of an
    # order always fall in different splits and every tested order keeps a family in training
    rng = np.random.default_rng(0)
    split_of, start = {}, 0
    for o in classes:
        fs = rng.permutation(sorted(set(fam[order == o])))
        for j, f in enumerate(fs):
            split_of[f] = (start + j) % INNER
        start += len(fs)
    sp = np.array([split_of[f] for f in fam])
    for i in range(INNER):
        tr, te = np.flatnonzero(sp != i), np.flatnonzero(sp == i)
        assert set(order[te]) <= set(order[tr]), sorted(set(order[te]) - set(order[tr]))
        clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(X[tr], order[tr])
        P[np.ix_(te, [classes.index(c) for c in clf.classes_])] = clf.predict_proba(X[te])
        print(f"split {i}: top-1 {np.mean(np.array(classes)[P[te].argmax(1)] == order[te]):.3f}", flush=True)
    d = pd.DataFrame({"family": fam, "order": order, "fold": fold})
    d["main_group"] = np.stack([H[:, GROUPS[g]].sum(1) for g in GN], 1).argmax(1)
    d["pred"] = np.array(classes)[P.argmax(1)]
    d = pd.concat([d, pd.DataFrame(P, columns=[f"p_{c}" for c in classes])], axis=1)
    fold = d.fold.to_numpy()
    np.savez_compressed(f"{SP}/order_probe_pred.npz", P=d[[f"p_{c}" for c in classes]].to_numpy(np.float32), classes=classes,
                        order=d.order.to_numpy(), family=d.family.to_numpy(), fold=fold, main_group=d.main_group.to_numpy())
z = np.load(f"{SP}/order_probe_pred.npz", allow_pickle=True)
classes = list(z["classes"])
d = pd.DataFrame({"family": z["family"], "order": z["order"], "fold": z["fold"], "main_group": z["main_group"]})
d["pred"] = np.array(classes)[z["P"].argmax(1)]
d = pd.concat([d, pd.DataFrame(z["P"].astype(np.float64), columns=[f"p_{c}" for c in classes])], axis=1)

# ── AUC per order ────────────────────────────────────────────────────────────
fams = sorted(set(d.family))
fidx = d.family.map({f: i for i, f in enumerate(fams)}).to_numpy()
sauc = make_sauc(bootstrap_counts(fams))
fold = d.fold.to_numpy()
sea = (d.main_group == GN.index("Sea")).to_numpy()
same_group = fold * len(GN) + d.main_group.to_numpy()
counts = bootstrap_counts(fams)
wauc = make_wauc(counts)


def auc_within(s, y, strata):
    # AUC within each stratum (fold x main group), averaged with the order's (bootstrap-weighted)
    # number of birds in it: each bird of the order ranked only against the other birds of its group
    P, BT, W, Wb = [], [], [], []
    for g in np.unique(strata[y]):
        m = strata == g
        if (~y[m]).sum() < 30:
            continue
        p, bt = wauc(s[m], y[m], fidx[m])
        P.append(p), BT.append(bt), W.append(y[m].sum()), Wb.append(counts[:, fidx[m & y]].sum(1))
    W, Wb, BT = np.array(W, float), np.stack(Wb, 1), np.stack(BT, 1)
    Wb = np.where(np.isnan(BT), 0, Wb)
    return float((np.array(P) * W).sum() / W.sum()), np.nansum(BT * Wb, 1) / Wb.sum(1)
rows = []
for c in sorted(set(d.order)):
    y = (d.order == c).to_numpy()
    s = d[f"p_{c}"].to_numpy()
    r = {"order": c, "n_img": int(y.sum()), "n_fam": int(d.family[y].nunique()), "sea_share": float(sea[y].mean()),
         "recall_top1": float((d.pred[y] == c).mean())}
    g = d.main_group[y].value_counts(normalize=True)
    r["main_group"], r["main_group_share"] = GN[g.index[0]], float(g.iloc[0])
    a, bt = sauc(s, y, fidx, fold)
    r["auc"], (r["auc_lo"], r["auc_hi"]) = a, ci(bt)
    if y.sum() >= 30 and d.family[y].nunique() >= 2:
        a, bt = auc_within(s, y, same_group)
        r["auc_same_group"], (r["auc_same_group_lo"], r["auc_same_group_hi"]) = a, ci(bt)
    ys = y[sea]
    if ys.sum() >= 30 and (~ys).sum() >= 30 and d.family[y & sea].nunique() >= 2:
        a, bt = sauc(s[sea], ys, fidx[sea], fold[sea])
        r["auc_among_sea"], (r["auc_among_sea_lo"], r["auc_among_sea_hi"]) = a, ci(bt)
    rows.append(r)
R = pd.DataFrame(rows).sort_values("sea_share", ascending=False)
R.to_csv(f"{SP}/order_probe.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))

# ── Sea orders vs. the rest ──────────────────────────────────────────────────
seaord = R.sea_share >= 0.5
summ = {"model": MODEL, "B": B, "min_families": MIN_FAM, "n_orders": int(len(R)),
        "top1": float(np.mean(d.pred == d.order)), "top1_sea_birds": float(np.mean(d.pred[sea] == d.order[sea])),
        "median_auc_sea_orders": float(R.auc[seaord].median()), "median_auc_other_orders": float(R.auc[~seaord].median()),
        "sea_orders": R.order[seaord].tolist()}
print(json.dumps(summ, indent=1))
json.dump(summ, open(f"{SP}/order_probe.json", "w"), indent=1)

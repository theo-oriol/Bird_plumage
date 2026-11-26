import gc
import json
import os
import pickle

import numpy as np
import pandas as pd

from paths import PROJECT_ROOT
from svlib import BASE, SP, B, NH, NAMES, GN, GROUPS, PAIRS, MIN_SIDE, EPS, bootstrap_counts, make_sauc, ci

# ── Settings ─────────────────────────────────────────────────────────────────
# Same sham training, other habitat labels: AOH (area of habitat, Jung level 1) instead of PHA. Clean
# images only (no ablation). Folds with an evaluation in both runs (AOH fold 0 has none), images present
# in both label sets. Every model scored on both label sets; AUCs compare images of the same fold only
# (each fold has its own model), family bootstrap shared by every comparison (paired differences).
AOH_DIR = os.environ.get("AOH_DIR", os.path.join(os.path.dirname(BASE.rstrip("/")), "aoh"))
AOH_RUN = "att_strip_sham_aoh_fold{k}"
FOLDS = [k for k in range(3) if os.path.exists(f"{AOH_DIR}/{AOH_RUN.format(k=k)}/eval/predictions.pkl")]
AOH_CSV = f"{PROJECT_ROOT}/data/cross/cross_version_1_FAM_AOH/valid_fold_{{k}}.csv"
LABEL_COLS = ["1", "2", "3", "4", "8", "12", "14", "9_11", "5_13_15", "6_7"]
MODELS = {"aoh": lambda k: f"{AOH_DIR}/{AOH_RUN.format(k=k)}", "sham": lambda k: f"{BASE}/sham_fold{k}",
          "main": lambda k: f"{BASE}/main_fold{k}"}


# ── Load ─────────────────────────────────────────────────────────────────────
def ref(path):
    df = pickle.load(open(f"{path}/eval/predictions.pkl", "rb"))
    df = df.loc[df.condition_name == "reference", ["stem", "family", "habitat", "reg_prob"]].copy()
    gc.collect()
    return df.set_index("stem")


S, H, fam, fold = {m: [] for m in MODELS}, {"aoh": [], "pha": []}, [], []
for k in FOLDS:
    d = {m: ref(f(k)) for m, f in MODELS.items()}
    stems = d["aoh"].index.intersection(d["sham"].index).intersection(d["main"].index)
    print(f"fold {k}: AOH {len(d['aoh'])}, PHA {len(d['sham'])}, both {len(stems)}", flush=True)
    assert d["sham"].loc[stems, "family"].equals(d["aoh"].loc[stems, "family"])
    for m in MODELS:
        S[m].append(np.stack(d[m].loc[stems, "reg_prob"].to_numpy()).astype(np.float64))
    ha, hp = (np.stack(d[m].loc[stems, "habitat"].to_numpy()).astype(np.float64) for m in ("aoh", "sham"))
    assert np.allclose(hp, np.stack(d["main"].loc[stems, "habitat"].to_numpy()))
    # the AOH model's targets are the AOH fold labels
    csv = pd.read_csv(AOH_CSV.format(k=k)).assign(stem=lambda x: x.name_of_img.str[:-4]).set_index("stem")
    assert np.allclose(ha, csv.loc[stems, LABEL_COLS].to_numpy() / 100, atol=1e-3)
    H["aoh"].append(ha), H["pha"].append(hp)
    fam.append(d["sham"].loc[stems, "family"].to_numpy()), fold.append(np.full(len(stems), k))
    del d
    gc.collect()
S = {m: np.concatenate(v) for m, v in S.items()}
H = {l: np.concatenate(v) for l, v in H.items()}
fam, fold = np.concatenate(fam), np.concatenate(fold)
fams = sorted(set(fam))
fidx = np.array([fams.index(f) for f in fam])
sauc = make_sauc(bootstrap_counts(fams))


# ── AUCs: 10 habitats, 5 groups (one vs. rest), 10 group pairs ───────────────
def auc(s, y, m=None):
    m = np.ones(len(s), bool) if m is None else m
    if y[m].sum() < MIN_SIDE or (~y[m]).sum() < MIN_SIDE:
        return np.nan, np.full(B, np.nan)
    return sauc(s[m], y[m], fidx[m], fold[m])


def levels(Hl, Sm):
    gshare = np.stack([Hl[:, GROUPS[g]].sum(1) for g in GN], 1)
    gs = gshare.argmax(1)
    go = np.log(np.stack([Sm[:, GROUPS[g]].sum(1) for g in GN], 1) + EPS)
    out = {"habitats": [auc(Sm[:, h], Hl[:, h] > 0) for h in range(NH)],
           "groups": [auc(Sm[:, GROUPS[g]].sum(1), gs == i) for i, g in enumerate(GN)],
           "pairs": [auc(go[:, a] - go[:, b], gs == a, (gs == a) | (gs == b)) for a, b in PAIRS]}
    return {lv: (np.array([x[0] for x in v]), np.stack([x[1] for x in v])) for lv, v in out.items()}


R = {(m, l): levels(H[l], S[m]) for m in MODELS for l in H}


def summ(r):
    P, BT = r
    return {"auc": P.tolist(), "ci": ci(BT).T.tolist(), "mean": float(np.nanmean(P)), "mean_ci": ci(np.nanmean(BT, 0)).tolist()}


def diff(a, b):
    D = a[1] - b[1]
    return {"delta": (a[0] - b[0]).tolist(), "ci": ci(D).T.tolist(), "mean": float(np.nanmean(a[0] - b[0])),
            "mean_ci": ci(np.nanmean(D, 0)).tolist()}


LEV = ("habitats", "groups", "pairs")
out = {"folds": FOLDS, "n_img": int(len(fam)), "n_fam": len(fams), "B": B, "habitats": NAMES, "groups": GN,
       "pairs": [f"{GN[a]} vs. {GN[b]}" for a, b in PAIRS],
       "auc": {f"{m}|{l}": {lv: summ(R[m, l][lv]) for lv in LEV} for m, l in R},
       # each model on its own labels; then the two sham models on the same labels
       "diff": {name: {lv: diff(R[a][lv], R[b][lv]) for lv in LEV} for name, a, b in
                [("aoh|aoh - sham|pha", ("aoh", "aoh"), ("sham", "pha")),
                 ("aoh|aoh - sham|aoh", ("aoh", "aoh"), ("sham", "aoh")),
                 ("aoh|pha - sham|pha", ("aoh", "pha"), ("sham", "pha")),
                 ("main|pha - sham|pha", ("main", "pha"), ("sham", "pha")),
                 ("aoh|aoh - main|pha", ("aoh", "aoh"), ("main", "pha"))]}}

# ── How different are the two label sets? ────────────────────────────────────
ga = np.stack([H["aoh"][:, GROUPS[g]].sum(1) for g in GN], 1)
gp = np.stack([H["pha"][:, GROUPS[g]].sum(1) for g in GN], 1)
sp_ = pd.Series(fam).str.cat(pd.Series(fold).astype(str))
out["labels"] = {
    "same_main_group": float(np.mean(ga.argmax(1) == gp.argmax(1))),
    "mean_abs_diff_habitat_share": float(np.abs(H["aoh"] - H["pha"]).sum(1).mean() / 2),
    "presence_agreement": (np.mean((H["aoh"] > 0) == (H["pha"] > 0), 0)).tolist(),
    "prevalence_aoh": np.mean(H["aoh"] > 0, 0).tolist(), "prevalence_pha": np.mean(H["pha"] > 0, 0).tolist(),
    "main_group_n_aoh": np.bincount(ga.argmax(1), minlength=len(GN)).tolist(),
    "main_group_n_pha": np.bincount(gp.argmax(1), minlength=len(GN)).tolist()}
json.dump(out, open(f"{SP}/aoh_check.json", "w"), indent=1, default=float)

# ── Print ────────────────────────────────────────────────────────────────────
for key, v in out["auc"].items():
    print(f"{key:10s} " + "  ".join(f"{lv} {v[lv]['mean']:.3f} [{v[lv]['mean_ci'][0]:.3f}, {v[lv]['mean_ci'][1]:.3f}]" for lv in LEV))
for key, v in out["diff"].items():
    print(f"{key:22s} " + "  ".join(f"{lv} {v[lv]['mean']:+.3f} [{v[lv]['mean_ci'][0]:+.3f}, {v[lv]['mean_ci'][1]:+.3f}]" for lv in LEV))
print(json.dumps({k: v for k, v in out["labels"].items() if not isinstance(v, list) or len(v) <= 5}, indent=1))

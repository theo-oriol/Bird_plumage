import json

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from svlib import SP, NAMES, load, arrays

# ── Settings ─────────────────────────────────────────────────────────────────
# Habitat structure on clean images: PCA of the habitat labels (shares) and of the model's log outputs,
# each habitat standardised. Habitat centre = mean position of the images whose main habitat it is.
# Groups of habitats: Ward clustering of the output centres on the two first axes.
# Output: results/data/habitat_gradient.json (variance per axis, centres on the two first axes, groups)
COLS = [0, 1, 2, 3, 4, 6, 7, 8, 9]  # Marine Intertidal dropped: almost never a main habitat
N_GROUPS = 5


def pca(X):
    pipe = make_pipeline(StandardScaler(), PCA())
    return pipe.fit_transform(X), pipe[-1].explained_variance_ratio_


def clusters(points):
    lab = fcluster(linkage(points, "ward"), N_GROUPS, "maxclust")
    return sorted((list(np.flatnonzero(lab == g)) for g in np.unique(lab)), key=min)


# ── Per model ────────────────────────────────────────────────────────────────
out = {"habitats": [NAMES[h] for h in COLS]}
for model in ("main", "sham"):
    H, S, _ = arrays(load(model))
    H, S = H[:, COLS], S[:, COLS]
    main = H.argmax(1)
    Yl, var_l = pca(H)
    Ym, var_m = pca(np.log(S + 1e-6))
    cl = np.array([Yl[main == h].mean(0) for h in range(len(COLS))])
    cm = np.array([Ym[main == h].mean(0) for h in range(len(COLS))])
    out[model] = {"var_labels": var_l.tolist(), "var_model": var_m.tolist(),
                  "centres_labels": cl[:, :2].tolist(), "centres_model": cm[:, :2].tolist(),
                  "groups": [[NAMES[COLS[h]] for h in g] for g in clusters(cm[:, :2])],
                  "dist_spearman": float(spearmanr(pdist(cl), pdist(cm))[0])}
    print(f"{model}: 2 axes = {var_l[:2].sum():.2f} of label variance, {var_m[:2].sum():.2f} of output variance; "
          f"groups {out[model]['groups']}", flush=True)

json.dump(out, open(f"{SP}/habitat_gradient.json", "w"), indent=1)
print(f"wrote {SP}/habitat_gradient.json")

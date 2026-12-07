import argparse
import os
import sys

import numpy as np
import torch
from skimage import color
from torch.utils.data import DataLoader

from paths import PROJECT_ROOT
from svlib import BASE, INTER

sys.path.insert(0, PROJECT_ROOT)
from src.configio import load_config  # noqa: E402
from src.datasets import folds  # noqa: E402
from src.datasets.eval_dataset import EvalDataset, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

# ── Settings ─────────────────────────────────────────────────────────────────
# Colour, lightness and joint histograms of each image, from the 16 crops the model saw: the boxes saved by
# scripts/extract_features.py (eval.npz for clean images, cond_<name>.npz for an ablation). The crops are rebuilt
# through the evaluation pipeline (median blur around the crops, then the ablation, with the evaluation's random
# draws), and each rebuilt crop is checked to sit exactly at its saved box: cropping the raw image at the boxes
# would miss the blur and the ablation. Per image, over the pixels of the 16 crops (every second pixel):
#   lightness: L* histogram (32 bins, 0-100) + mean, std, 5 percentiles                      (39)
#   colour:    joint a*b* histogram (8 x 8) + per channel a*, b*, chroma: 32 bins + mean, std, 5 percentiles (64 + 117)
#   joint:     joint L*a*b* histogram (8 x 8 x 8)                                            (512)
#   features:  joint, then L, a, b, chroma blocks: the input of hist_baseline.py                (668)
# Output: results/intermediate/hist_boxes/<name>_fold<k>.npz (stem, boxes, lightness, colour, joint, features)
# Usage (from report/): python hist_from_boxes.py [--condition A2] [--folds 0,1,2]
MODEL = "main"
Q = [5, 25, 50, 75, 95]
RANGES = {"L": (0, 100), "a": (-60, 60), "b": (-60, 80), "chroma": (0, 90)}
# RGB -> CIELAB lookup table on 6-bit channels
_g = (np.arange(64) * 4 + 2) / 255.0
LUT = color.rgb2lab(np.stack(np.meshgrid(_g, _g, _g, indexing="ij"), -1).reshape(1, -1, 3))[0].astype(np.float32)
MEAN, STD = np.asarray(IMAGENET_MEAN, np.float32), np.asarray(IMAGENET_STD, np.float32)


# ── Histograms of one bag ────────────────────────────────────────────────────
def block(x, r, n):
    h, _ = np.histogram(np.clip(x, *r), bins=32, range=r)
    return np.concatenate([h / n, [x.mean(), x.std()], np.percentile(x, Q)])


def hists(crops):
    # crops: (16, 224, 224, 3) uint8 RGB
    px = crops[:, ::2, ::2].reshape(-1, 3) >> 2
    lab = LUT[(px[:, 0].astype(np.int32) << 12) | (px[:, 1].astype(np.int32) << 6) | px[:, 2]]
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    n = len(px)
    joint = np.histogramdd(lab, bins=(8, 8, 8), range=(RANGES["L"], RANGES["a"], RANGES["b"]))[0].ravel() / n
    blocks = {k: block(x, RANGES[k], n) for k, x in (("L", L), ("a", a), ("b", b), ("chroma", np.hypot(a, b)))}
    ab = joint.reshape(8, 8, 8).sum(0).ravel()
    colour = np.concatenate([ab, blocks["a"], blocks["b"], blocks["chroma"]])
    feats = np.concatenate([joint, blocks["L"], blocks["a"], blocks["b"], blocks["chroma"]])
    return blocks["L"], colour, joint, feats


def to_uint8(t):
    # normalized (16, 3, 224, 224) tensor back to the uint8 crops built by the chain
    x = t.permute(0, 2, 3, 1).numpy() * STD + MEAN
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", default="reference")
    p.add_argument("--folds", default="0,1,2")
    p.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "eval.yaml"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    args = p.parse_args()
    cfg = load_config(args.config)
    name = "eval" if args.condition == "reference" else f"cond_{args.condition}"
    out_dir = f"{INTER}/hist_boxes"
    os.makedirs(out_dir, exist_ok=True)
    for k in map(int, args.folds.split(",")):
        out = f"{out_dir}/{name}_fold{k}" + ("_smoke" if args.limit else "") + ".npz"
        if os.path.exists(out):
            print(f"{out} exists, skipped")
            continue
        z = np.load(f"{BASE}/{MODEL}_fold{k}/eval/features/{name}.npz", allow_pickle=True)
        stems, boxes = z["stem"][:args.limit], z["boxes"][:args.limit]
        pos = {s: i for i, s in enumerate(stems)}
        valid = folds.load_fold(cfg, k, "valid")
        ds = EvalDataset(valid[valid.stem.isin(pos)], cfg)
        ds._items = sorted((it for it in ds._items if it[1].name == args.condition and it[0] in pos), key=lambda it: pos[it[0]])
        assert len(ds._items) == len(stems), (len(ds._items), len(stems))
        dl = DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.workers)
        R = {key: [] for key in ("lightness", "colour", "joint", "features")}
        for i, item in enumerate(dl):
            assert item["stem"] == stems[i]
            # the rebuilt crops must sit exactly at the saved boxes
            assert np.array_equal(np.asarray(item["positions"]), boxes[i]), (item["stem"], item["positions"], boxes[i])
            for key, v in zip(R, hists(to_uint8(item["crops"]))):
                R[key].append(v.astype(np.float32))
            if (i + 1) % 2000 == 0:
                print(f"fold {k} {args.condition}: {i + 1}/{len(stems)}", flush=True)
        np.savez(out, stem=stems, boxes=boxes, **{key: np.stack(v) for key, v in R.items()})
        print(f"fold {k} {args.condition}: {len(stems)} images, boxes checked -> {out}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()

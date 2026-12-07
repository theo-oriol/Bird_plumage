#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make `src` importable

from src import color  # noqa: E402
from src.configio import load_config  # noqa: E402
from src.datasets import folds  # noqa: E402
from src.datasets.eval_dataset import EvalDataset  # noqa: E402
from src.evaluation.conditions import fixed_conditions  # noqa: E402
from src.evaluation.run_eval import load_checkpoint  # noqa: E402
from src.model.bagmodel import BagModel  # noqa: E402

# ── Settings ─────────────────────────────────────────────────────────────────
# Per image of one fold, under every evaluation condition (clean, the 22 fixed ablations and the 8 single-colour
# removals A6, on the birds that carry the colour), with the evaluation crops of evaluate.py:
#   stem, family, habitat (label shares)
#   boxes          (N, 16, 3) int32   (size, y, x) of each crop in the image, top-left corner, in pixels
#   attention      (N, 16)    float32 attention weight of each crop (sums to 1)
#   crop_features  (N, 16, d) float16 backbone feature of each crop (what the attention pool reads)
#   bag_feature    (N, d)     float32 attention-weighted mean of the crop features (what the heads read)
#   reg_prob, cls_prob (N, 10)        outputs of the regression and classification heads
#   votes          (N, 16, 10) float16 regression output for a bag made of that crop alone
#   uniform        (N, 10)    float32 regression output with equal weights (mean crop feature)
# Written to <run>/eval/features/: eval.npz (clean) and cond_<condition>.npz. A file that already has every key is
# skipped, an older one without the crop features is redone. --draws N: the crop draws 0..N-1 of variance_crop.py
# instead (draw<k>.npz, clean images).
# Cost per fold and condition: about 25 min on one GPU and 0.6 GB (0.05 GB with --no-crop-features).
KEYS = ("stem", "boxes", "attention", "crop_features", "bag_feature", "reg_prob", "cls_prob", "votes", "uniform")


# ── Conditions ───────────────────────────────────────────────────────────────
def a6_manifest(args, cfg, run_dir: Path):
    # which birds carry each colour: the manifest of the evaluation, else rebuilt from its predictions.pkl
    # (the A6 rows evaluate.py wrote), so the same birds as the evaluated A6 conditions
    path = Path(args.a6_manifest) if args.a6_manifest else Path(cfg["runs_dir"]) / "a6_presence_manifest.csv"
    if path.exists():
        return pd.read_csv(path)
    pred = run_dir / "eval" / "predictions.pkl"
    if not pred.exists():
        print(f"no A6 manifest ({path}) and no {pred}: A6 conditions skipped")
        return None
    p = pd.read_pickle(pred)[["stem", "condition_name"]]
    m = pd.DataFrame({"stem": p["stem"].unique()})
    for cat in color.DELHEY_CHROMATIC_CATEGORIES:
        m[cat] = m["stem"].isin(p.loc[p["condition_name"] == f"A6_{cat}", "stem"])
    print(f"A6 birds from {pred}")
    return m


def condition_names(args, manifest):
    fixed = [c.name for c in fixed_conditions()]
    a6 = [f"A6_{c}" for c in color.DELHEY_CHROMATIC_CATEGORIES] if manifest is not None else []
    if args.conditions == "all":
        return fixed + a6
    names = args.conditions.split(",")
    unknown = sorted(set(names) - set(fixed) - {f"A6_{c}" for c in color.DELHEY_CHROMATIC_CATEGORIES})
    if unknown:
        sys.exit(f"unknown conditions: {unknown}; known: {fixed + a6}")
    return names


# ── One condition ────────────────────────────────────────────────────────────
def extract(model, dataset, items, device, batch_size, workers, desc, crop_features):
    # the pool's input = crop features (B, 16, d), its output = (bag feature (B, d), attention (B, 16))
    seen = {}
    hook = model.pool.register_forward_hook(lambda _m, i, o: seen.update(crops=i[0], bag=o[0]))
    dataset._items = items
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    out = {k: [] for k in KEYS if crop_features or k != "crop_features"}
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, unit="bag", unit_scale=batch_size):
            cls_logits, reg_logits, attention = model(batch["crops"].to(device))
            feats = seen["crops"]
            out["stem"] += list(batch["stem"])
            out["boxes"].append(batch["positions"].numpy().astype(np.int32))
            out["attention"].append(attention.float().cpu().numpy())
            if crop_features:
                out["crop_features"].append(feats.float().cpu().numpy().astype(np.float16))
            out["bag_feature"].append(seen["bag"].float().cpu().numpy())
            out["reg_prob"].append(F.softmax(reg_logits, -1).float().cpu().numpy())
            out["cls_prob"].append(torch.sigmoid(cls_logits).float().cpu().numpy())
            out["votes"].append(F.softmax(model.heads.reg_head(feats), -1).float().cpu().numpy().astype(np.float16))
            out["uniform"].append(F.softmax(model.heads.reg_head(feats.mean(1)), -1).float().cpu().numpy())
    hook.remove()
    return {k: np.array(v) if k == "stem" else np.concatenate(v) for k, v in out.items()}


def complete(path: Path, crop_features: bool) -> bool:
    if not path.exists():
        return False
    with np.load(path, allow_pickle=True) as z:
        need = set(KEYS) if crop_features else set(KEYS) - {"crop_features"}
        return need <= set(z.files)


# ── Main ─────────────────────────────────────────────────────────────────────
# Usage: python scripts/extract_features.py --checkpoint runs/<run>/checkpoints/best.pt --fold 0 [--conditions all]
#        e.g. --conditions reference,A1,A2,A7,A5,A4_theta0_L41,A3_h16_r1,A3_h1_r1 for the report only
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="<run>/checkpoints/best.pt")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "eval.yaml"))
    parser.add_argument("--conditions", default="all", help="'all' or comma-separated names (reference, A1, A3_h16_r1, A6_blue, ...)")
    parser.add_argument("--draws", type=int, default=None, help="clean images with the crop draws 0..N-1 of variance_crop.py instead")
    parser.add_argument("--no-crop-features", action="store_true", help="leave out the crop features (12 times smaller files)")
    parser.add_argument("--a6-manifest", default=None, help="default: <runs_dir>/a6_presence_manifest.csv, else the run's predictions.pkl")
    parser.add_argument("--out-dir", default=None, help="default: <run>/eval/features")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="first N images only (smoke test, *_smoke.npz)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint = Path(args.checkpoint)
    run_dir = checkpoint.parents[1]  # <run>/checkpoints/best.pt -> <run>
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "eval" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BagModel(cfg).to(device)
    load_checkpoint(model, checkpoint)
    model.eval()

    valid_df = folds.load_fold(cfg, args.fold, "valid")
    if args.limit:
        valid_df = valid_df.iloc[:args.limit]
    if valid_df.empty:
        sys.exit("no images in this fold: is the dataset disk mounted (DATASETS_DIR in .env)?")
    info = valid_df.set_index("stem")
    crop_features = not args.no_crop_features
    workers = args.workers if args.workers is not None else cfg["num_workers"]
    batch_size = cfg.get("micro_batch_size", 16)

    if args.draws is not None:
        jobs = [(f"draw{d}", EvalDataset(valid_df, cfg, draw=d), "reference") for d in range(args.draws)]
    else:
        manifest = a6_manifest(args, cfg, run_dir)
        dataset = EvalDataset(valid_df, cfg, a6_manifest=manifest)
        jobs = [("eval" if c == "reference" else f"cond_{c}", dataset, c) for c in condition_names(args, manifest)]

    for name, dataset, condition in jobs:
        path = out_dir / (f"{name}_smoke.npz" if args.limit else f"{name}.npz")
        if complete(path, crop_features):
            print(f"{path} complete, skipped")
            continue
        all_items = dataset._items
        items = [it for it in all_items if it[1].name == condition]
        if not items:
            print(f"{condition}: no image, skipped")
            continue
        r = extract(model, dataset, items, device, batch_size, workers, f"fold {args.fold} {condition}", crop_features)
        dataset._items = all_items
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **r, condition=condition, family=info.loc[r["stem"], "family"].to_numpy().astype(str),
                 habitat=np.stack(info.loc[r["stem"], "habitat"].to_numpy()).astype(np.float32))
        os.replace(tmp, path)  # never leave a half-written file under the final name
        print(f"{condition}: {len(r['stem'])} images -> {path}")


if __name__ == "__main__":
    main()

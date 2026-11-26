import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from paths import PROJECT_ROOT

sys.path.insert(0, PROJECT_ROOT)
from src.configio import load_config  # noqa: E402
from src.datasets import folds  # noqa: E402
from src.datasets.eval_dataset import EvalDataset  # noqa: E402
from src.model.bagmodel import BagModel  # noqa: E402

# ── Settings ─────────────────────────────────────────────────────────────────
# For every clean image of one fold, per crop draw: the attention of each crop, its box in the image,
# its feature (backbone output, what the attention pool reads) and the final feature of the bag
# (attention-weighted mean of the crop features, what the heads read), with the model's outputs.
# Default: the evaluation crops of evaluate.py (eval.npz). --draws N: the crop draws 0..N-1 of variance_crop.py
# instead (draw<k>.npz, same crops as its draw k). --conditions A1,A7,...: the evaluation crops under these
# ablations instead (cond_<name>.npz, light: attention, bag outputs, the vote of each crop alone and the
# output with equal weights; no features).


# ── Checkpoint ───────────────────────────────────────────────────────────────
def load_checkpoint(model: BagModel, checkpoint_path: Path) -> None:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.backbone.load_state_dict(state["backbone"])
    model.pool.load_state_dict(state["pool"])
    model.heads.load_state_dict(state["heads"])


# ── One draw ─────────────────────────────────────────────────────────────────
def extract(model, cfg, valid_df, draw, device, workers, condition="reference"):
    # the pool's input = crop features (B, N, d), its output = (bag feature (B, d), attention (B, N))
    seen = {}
    hook = model.pool.register_forward_hook(lambda _m, i, o: seen.update(crops=i[0], bag=o[0]))
    dataset = EvalDataset(valid_df, cfg, draw=draw)  # draw None = evaluation crops
    dataset._items = [it for it in dataset._items if it[1].name == condition]
    loader = DataLoader(dataset, batch_size=cfg.get("micro_batch_size", 16), shuffle=False, num_workers=workers)
    light = condition != "reference"
    keys = (("stem", "attention", "boxes", "reg_prob", "votes", "uniform") if light else
            ("stem", "attention", "boxes", "crop_features", "bag_feature", "reg_prob", "cls_prob"))
    out = {k: [] for k in keys}
    desc = condition if light else "eval crops" if draw is None else f"draw {draw}"
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, unit="bag"):
            crops = batch["crops"].to(device)
            cls_logits, reg_logits, attention = model(crops)
            out["stem"] += list(batch["stem"])
            out["attention"].append(attention.float().cpu().numpy())
            out["boxes"].append(batch["positions"].numpy())
            out["reg_prob"].append(F.softmax(reg_logits, dim=-1).float().cpu().numpy())
            if light:
                # vote of each crop = output for a bag of that crop alone; equal weights = heads on the mean crop feature
                feats = seen["crops"]
                out["votes"].append(F.softmax(model.heads.reg_head(feats), -1).float().cpu().numpy().astype(np.float16))
                out["uniform"].append(F.softmax(model.heads.reg_head(feats.mean(1)), -1).float().cpu().numpy())
                continue
            out["crop_features"].append(seen["crops"].float().cpu().numpy().astype(np.float16))
            out["bag_feature"].append(seen["bag"].float().cpu().numpy())
            out["cls_prob"].append(torch.sigmoid(cls_logits).float().cpu().numpy())
    hook.remove()
    return {k: np.array(v) if k == "stem" else np.concatenate(v) for k, v in out.items()}


# ── Main ─────────────────────────────────────────────────────────────────────
# Usage (from report/): python extract_features.py --checkpoint ../runs/<run>/checkpoints/best.pt --fold 0
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "eval.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--draws", type=int, default=None, help="draws 0..N-1 of variance_crop.py instead of the evaluation crops")
    parser.add_argument("--conditions", default=None, help="comma-separated ablations (A1,A4_theta0_L41,...): their evaluation crops instead")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint_path = Path(args.checkpoint)
    out_dir = checkpoint_path.parents[1] / "eval" / "features"  # .../<run>/checkpoints/best.pt -> .../<run>/eval/features
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BagModel(cfg).to(device)
    load_checkpoint(model, checkpoint_path)
    model.eval()

    valid_df = folds.load_fold(cfg, args.fold, "valid")
    if args.limit:
        valid_df = valid_df.iloc[:args.limit]
    if valid_df.empty:
        sys.exit("no images in this fold: is the dataset disk mounted (DATASETS_DIR in .env)?")
    info = valid_df.set_index("stem")

    if args.conditions:
        jobs = [(None, c, f"cond_{c}") for c in args.conditions.split(",")]
    else:
        jobs = [(d, "reference", "eval" if d is None else f"draw{d}") for d in ([None] if args.draws is None else range(args.draws))]
    workers = args.workers if args.workers is not None else cfg["num_workers"]
    for draw, condition, name in jobs:
        out_path = out_dir / (f"{name}_smoke.npz" if args.limit else f"{name}.npz")
        if out_path.exists():
            print(f"{out_path} exists, skipped")
            continue
        r = extract(model, cfg, valid_df, draw, device, workers, condition)
        if not len(r["stem"]):
            sys.exit(f"no item named {condition} in the evaluation conditions")
        # boxes: (size, y, x) of each crop in the image, top-left corner, in pixels
        np.savez(out_path, **r, family=info.loc[r["stem"], "family"].to_numpy().astype(str),
                 habitat=np.stack(info.loc[r["stem"], "habitat"].to_numpy()).astype(np.float32))
        print(f"{name}: {len(r['stem'])} images -> {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

from src.evaluation.a6_presence import MANIFEST_COLUMNS, compute_presence_row
from src.env import expand_config
from src.view_paths import resolve_view_dirs, view_of_name

# ── Worker state (set once per process) ──────────────────────────────────────
_VIEW_DIRS = None


def _init_worker(view_dirs: dict) -> None:
    global _VIEW_DIRS
    _VIEW_DIRS = view_dirs


def _process_one(stem: str) -> dict:
    # each stem lives in its own view's folders (Back, Belly, Side)
    dirs = _VIEW_DIRS[view_of_name(stem)]
    return compute_presence_row(dirs["dataset_dir"], stem, dataset_a6_class_dir=dirs["dataset_a6_class_dir"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "paths.yaml"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only process the first N specimens (smoke test)")
    args = parser.parse_args()

    # ── Paths ────────────────────────────────────────────────────────────────
    with open(args.config) as f:
        paths_cfg = expand_config(yaml.safe_load(f))
    view_dirs = resolve_view_dirs(paths_cfg)
    out_path = Path(paths_cfg["runs_dir"]) / "a6_presence_manifest.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Specimens still to do ────────────────────────────────────────────────
    # the specimens of the three views (the evaluation scores every view)
    stems = sorted(p.name[: -len(".rgb.zst")] for d in view_dirs.values() for p in d["dataset_dir"].glob("*.rgb.zst"))
    if args.limit:
        stems = stems[: args.limit]

    already_done = set()
    if out_path.exists():
        with open(out_path) as f:
            already_done = {row["stem"] for row in csv.DictReader(f)}
    todo = [s for s in stems if s not in already_done]
    print(f"{len(stems)} specimens total, {len(already_done)} already done, {len(todo)} to do")
    if all(d["dataset_a6_class_dir"] for d in view_dirs.values()):
        n_cached = sum(1 for d in view_dirs.values() for _ in d["dataset_a6_class_dir"].glob("*.delhey_labels.zst"))
        print(f"classification cache: {n_cached} specimens ready")

    # ── Classify in parallel, appending one row per specimen ─────────────────
    write_header = not out_path.exists()
    t0 = time.time()
    with open(out_path, "a", newline="") as f, ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(view_dirs,)
    ) as pool:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        if write_header:
            writer.writeheader()
        for row in tqdm(pool.map(_process_one, todo, chunksize=4), total=len(todo)):
            writer.writerow(row)
            f.flush()  # a killed run loses nothing

    if todo:
        elapsed = time.time() - t0
        print(f"done: {len(todo)} specimens in {elapsed:.0f}s ({elapsed/len(todo):.2f}s/specimen, {args.workers} workers)")


if __name__ == "__main__":
    main()

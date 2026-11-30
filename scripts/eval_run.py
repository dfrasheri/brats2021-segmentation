"""Evaluate one cross-validation checkpoint on its own test fold.

Called by study_runner.py right after each training run, so results build up
while the study is still going instead of all at the end. Writes one CSV per
run to results/cv_runs/<run>.csv with, per test patient:

  Dice / HD95 / sensitivity per region (WT, TC, ET)
  ground-truth and predicted region volumes (for size-stratified analysis)
  inference time

  python scripts/eval_run.py --checkpoint checkpoints/nnunet_style_f0_s42_best.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from src.config import RESULTS_DIR, N_FOLDS, SEED, CV_VAL_RATIO, get_device
from src.checkpoint import load_model
from src.data import kfold_split, load_case
from src.inference import predict_case
from src.metrics import evaluate_segmentation, REGIONS

RUN_RE = re.compile(r"^(?P<config>.+?)(?P<sched>_L\d+k)?_f(?P<fold>\d+)_s(?P<seed>\d+)$")
OUT_DIR = RESULTS_DIR / "cv_runs"
# Predicted masks (uint8, brain-cropped space, internal labels 0-3), kept so
# lesion-wise metrics, ensembles and post-processing can be computed later
# without re-running inference. Gitignored; ~10 GB for the whole study.
PRED_DIR = RESULTS_DIR.parent / "predictions"


def parse_run(name):
    m = RUN_RE.match(name)
    if not m:
        raise ValueError(f"not a CV run name: {name}")
    d = m.groupdict()
    return {"config": d["config"], "schedule": (d["sched"] or "").lstrip("_") or "L2k",
            "fold": int(d["fold"]), "seed": int(d["seed"])}


def region_voxels(seg):
    seg = np.asarray(seg)
    return {"WT": int((seg > 0).sum()), "TC": int(np.isin(seg, (1, 3)).sum()),
            "ET": int((seg == 3).sum())}


def score_case(pred, seg):
    """Runs in a worker process: metrics plus region volumes for one patient."""
    return evaluate_segmentation(pred, seg), region_voxels(seg), region_voxels(pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cpu-workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="override the output CSV (for testing)")
    args = ap.parse_args()

    if args.limit and not args.out:
        sys.exit("--limit writes a partial result; pass --out so the study's CSV is not overwritten")
    ck = Path(args.checkpoint)
    run = ck.stem.replace("_best", "")
    meta = parse_run(run)
    out = Path(args.out) if args.out else OUT_DIR / f"{run}.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    model, cfg = load_model(ck, device)
    _, _, test_ids = kfold_split(fold=meta["fold"], n_folds=N_FOLDS, seed=SEED, val_ratio=CV_VAL_RATIO)
    test_ids = test_ids[:args.limit] if args.limit else test_ids

    # The GPU predicts one patient at a time while a CPU pool computes the
    # metrics (HD95 is CPU-bound and was ~80% of evaluation time).
    pred_dir = PRED_DIR / run
    # At most 2 x workers patients in flight, so masks never pile up in RAM.
    rows = []
    t_start = time.time()

    def collect(item):
        case_id, dt, fut = item
        res, gt_v, pr_v = fut.result()
        rows.append({"run": run, **meta, "case_id": case_id, "inference_s": dt,
                     **{f"{r}_{m}": res[r][m] for r in REGIONS
                        for m in ("dice", "hd95", "sensitivity")},
                     **{f"{r}_gt_vox": gt_v[r] for r in REGIONS},
                     **{f"{r}_pred_vox": pr_v[r] for r in REGIONS}})
        if len(rows) % 50 == 0:
            print(f"  eval {run}: {len(rows)}/{len(test_ids)}", flush=True)

    with ProcessPoolExecutor(max_workers=args.cpu_workers) as pool:
        pending = []
        for case_id in test_ids:
            img, seg = load_case(case_id)
            t0 = time.time()
            pred = predict_case(model, img, normalization=cfg["normalization"], device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            if not args.out:
                pred_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(pred_dir / f"{case_id}.npz", pred=pred.astype(np.uint8))
            pending.append((case_id, dt, pool.submit(score_case, pred, seg)))
            while len(pending) > 2 * args.cpu_workers:
                collect(pending.pop(0))
        for item in pending:
            collect(item)

    df = pd.DataFrame(rows)
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out)                      # atomic: a half-written CSV never looks finished
    print(f"eval {run}: {len(df)} patients in {(time.time() - t_start) / 60:.1f} min  "
          + "  ".join(f"{r} {df[f'{r}_dice'].mean():.4f}" for r in REGIONS), flush=True)


if __name__ == "__main__":
    main()

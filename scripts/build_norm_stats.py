"""Precompute whole-volume normalisation statistics for every cached patient.

Writes cache/<case>_stats.npy (float64 [4,4]: clip low, clip high, mean, std
per channel), which PatchDataset uses so a training patch is normalised
exactly the way inference normalises the whole volume. Skips existing files.

  python scripts/build_norm_stats.py --workers 8
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.config import CACHE_DIR
from src.preprocessing import channel_stats


def one(case_id):
    out = CACHE_DIR / f"{case_id}_stats.npy"
    if out.exists():
        return case_id, "cached"
    img = np.load(CACHE_DIR / f"{case_id}_img.npy").astype(np.float32)
    stats = channel_stats(img)
    if not np.isfinite(stats).all():
        return case_id, f"non-finite stats {stats.tolist()}"
    tmp = out.with_name(out.stem + ".tmp.npy")
    np.save(tmp, stats)
    tmp.replace(out)
    return case_id, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ids = sorted(p.name[:-len("_img.npy")] for p in CACHE_DIR.glob("*_img.npy"))
    bad = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (cid, status) in enumerate(ex.map(one, ids, chunksize=8), 1):
            if status not in ("ok", "cached"):
                bad += 1
                print(f"  {cid}: {status}", flush=True)
            if i % 250 == 0:
                print(f"  {i}/{len(ids)}", flush=True)
    print(f"done: {len(ids)} patients, {bad} problems")


if __name__ == "__main__":
    main()

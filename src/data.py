"""Patch-based dataset over the preprocessed .npy cache.

Full 240x240x155x4 volumes do not fit in 8 GB of VRAM, so training samples
128^3 patches. Sampling is biased toward tumour: purely random 128^3 patches in
a mostly-background volume would spend a short run learning to predict zeros.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import (
    CACHE_DIR, MANIFEST_CSV, RESULTS_DIR, PATCH_SIZE, SEED, FG_PATCH_PROB,
    SUBSET_SIZE, TRAIN_RATIO, VAL_RATIO,
)
from .preprocessing import normalize_volume, augment_patch, channel_stats


def cached_case_ids():
    """Case ids present in the cache, in deterministic order."""
    csv = CACHE_DIR / "cached_cases.csv"
    if csv.exists():
        return sorted(pd.read_csv(csv)["case_id"].tolist())
    return sorted(p.name.replace("_img.npy", "") for p in CACHE_DIR.glob("*_img.npy"))


def manifest_case_ids(n=None, seed=SEED):
    """Complete patients from the manifest; with `n`, the same deterministic
    subset build_cache.py --n draws. None if the manifest is absent."""
    if not MANIFEST_CSV.exists():
        return None
    cases = pd.read_csv(MANIFEST_CSV)
    cases = cases[cases["complete"]].reset_index(drop=True)
    if n is not None:
        cases = cases.sample(n=min(n, len(cases)), random_state=seed)
    return sorted(cases["case_id"].tolist())


def readme_subset_ids():
    """The 300 patients behind the README results, independent of what the
    cache currently holds (building the full 1,251 cache must not silently
    change the single-split test set)."""
    ids = manifest_case_ids(SUBSET_SIZE)
    return ids if ids is not None else cached_case_ids()


def _check_against_reported_test_set(test):
    """Fail loudly if the test split no longer matches the one the README reports."""
    csv = RESULTS_DIR / "metrics_per_case.csv"
    if not csv.exists():
        return
    reported = set(pd.read_csv(csv)["case_id"])
    if reported and reported != set(test):
        raise RuntimeError(
            f"test split ({len(test)} patients) differs from the {len(reported)} patients in "
            f"{csv}; the README results would no longer be comparable")


def split_cases(case_ids=None, seed=SEED):
    """Deterministic patient-level split.

    Splitting by patient (never by slice or patch) is what keeps the test score
    honest: two patches from one brain are near-duplicates, so a slice-level
    split leaks the test set into training. Without explicit ids this is the
    README's 300-patient split, checked against the reported test set.
    """
    default = case_ids is None
    ids = sorted(readme_subset_ids() if default else case_ids)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ids))
    ids = [ids[i] for i in perm]

    n = len(ids)
    n_train = int(round(n * TRAIN_RATIO))
    n_val = int(round(n * VAL_RATIO))
    train, val, test = ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]
    if default and seed == SEED:
        _check_against_reported_test_set(test)
    return train, val, test


def kfold_split(case_ids=None, fold=0, n_folds=5, seed=SEED, val_ratio=0.10):
    """Patient-level k-fold split: (train, val, test) for one fold.

    Every patient lands in exactly one test fold across the k folds, so the
    pooled out-of-fold predictions cover the whole dataset once. A validation
    slice is carved from the remaining folds for checkpoint selection, so the
    test fold is never used to choose a model.
    """
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")
    if case_ids is None:
        # All complete patients from the manifest, so the folds are the same
        # whatever the cache holds (and identical to nnunet/convert.py splits).
        case_ids = manifest_case_ids()
        if case_ids is None:
            case_ids = cached_case_ids()
    ids = sorted(case_ids)
    rng = np.random.RandomState(seed)
    ids = [ids[i] for i in rng.permutation(len(ids))]

    folds = np.array_split(np.arange(len(ids)), n_folds)
    test = [ids[i] for i in folds[fold]]
    rest = [ids[i] for k, f in enumerate(folds) if k != fold for i in f]
    # Shuffle before carving out validation, with a fold-specific stream:
    # without it, folds 1-4 all took their validation patients from the start
    # of fold 0's block, i.e. the same patients for checkpoint selection.
    rest_rng = np.random.RandomState(np.random.SeedSequence([seed, fold]).generate_state(4))
    rest = [rest[i] for i in rest_rng.permutation(len(rest))]
    n_val = max(1, int(round(len(rest) * val_ratio)))
    return rest[n_val:], rest[:n_val], test


def load_case(case_id):
    """Return (img float32 [4,H,W,D], seg uint8 [H,W,D]) straight from cache."""
    img = np.load(CACHE_DIR / f"{case_id}_img.npy").astype(np.float32)
    seg = np.load(CACHE_DIR / f"{case_id}_seg.npy")
    return img, seg


def load_stats(case_id):
    """Whole-volume normalisation statistics (scripts/build_norm_stats.py)."""
    p = CACHE_DIR / f"{case_id}_stats.npy"
    if p.exists():
        return np.load(p)
    img, _ = load_case(case_id)              # fallback: compute (slow, ~1 s)
    return channel_stats(img)


def _random_patch(img, seg, patch_size, rng, fg_prob):
    """Crop one patch, padding first if the volume is smaller than the patch."""
    _, H, W, D = img.shape
    ph, pw, pd = patch_size

    pad = [max(0, ph - H), max(0, pw - W), max(0, pd - D)]
    if any(pad):
        img = np.pad(img, ((0, 0), (0, pad[0]), (0, pad[1]), (0, pad[2])))
        seg = np.pad(seg, ((0, pad[0]), (0, pad[1]), (0, pad[2])))
        _, H, W, D = img.shape

    centre = None
    if rng.rand() < fg_prob:
        fg = np.argwhere(seg > 0)
        if len(fg):
            centre = fg[rng.randint(len(fg))]

    if centre is None:
        start = [rng.randint(0, max(1, H - ph + 1)),
                 rng.randint(0, max(1, W - pw + 1)),
                 rng.randint(0, max(1, D - pd + 1))]
    else:
        start = [int(np.clip(centre[i] - p // 2, 0, max(0, s - p)))
                 for i, (p, s) in enumerate(zip((ph, pw, pd), (H, W, D)))]

    sl = tuple(slice(s, s + p) for s, p in zip(start, (ph, pw, pd)))
    return img[(slice(None),) + sl], seg[sl]


class PatchDataset(Dataset):
    """Yields random patches. Length is an iteration budget, not a patient count."""

    def __init__(self, case_ids, iterations, normalization="zscore",
                 augment=False, patch_size=PATCH_SIZE, seed=SEED, fg_prob=FG_PATCH_PROB):
        self.case_ids = list(case_ids)
        self.iterations = int(iterations)
        self.normalization = normalization
        self.augment = augment
        self.patch_size = patch_size
        self.fg_prob = fg_prob
        self.seed = seed
        if not self.case_ids:
            raise ValueError("PatchDataset got an empty case list - is the cache built?")

    def __len__(self):
        return self.iterations

    def __getitem__(self, idx):
        # Seeded per item so a run is reproducible across workers and restarts.
        # SeedSequence([seed, idx]) gives independent streams per seed: the old
        # RandomState(seed + idx) made seed 43's item i identical to seed 42's
        # item i+1, so different "seeds" saw almost the same data.
        rng = np.random.RandomState(np.random.SeedSequence([self.seed, idx]).generate_state(4))
        case_id = self.case_ids[rng.randint(len(self.case_ids))]
        # Memory-map the image and read only the patch: loading the whole
        # float16 volume (~30 MB) for one 128^3 patch made data loading, not
        # the GPU, the bottleneck. Values are identical to load_case.
        img = np.load(CACHE_DIR / f"{case_id}_img.npy", mmap_mode="r")
        seg = np.load(CACHE_DIR / f"{case_id}_seg.npy")

        stats = load_stats(case_id)
        img, seg = _random_patch(img, seg, self.patch_size, rng, self.fg_prob)
        img = normalize_volume(np.asarray(img, dtype=np.float32), method=self.normalization,
                               stats=stats)
        if self.augment:
            img, seg = augment_patch(img, seg, rng)

        return (torch.from_numpy(np.ascontiguousarray(img)).float(),
                torch.from_numpy(np.ascontiguousarray(seg)).long())

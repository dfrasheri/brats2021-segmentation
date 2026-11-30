# BraTS 2021 — Brain Tumour Segmentation

[![tests](https://github.com/dfrasheri/brats2021-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/dfrasheri/brats2021-segmentation/actions/workflows/tests.yml)

3D segmentation of brain tumours in multi-modal MRI, built end to end: data acquisition and
validation, a preprocessing cache, patch-based training, sliding-window inference, and per-region
evaluation against the metrics the BraTS challenge actually scores.

Three configurations are trained and compared under an identical budget, so the comparison is
between methods rather than between amounts of compute.

> **Compute budget, stated up front.** Everything here was trained on a single RTX 4070 Laptop
> (8.6 GB VRAM) in about **25 minutes of total GPU time**, on a 300-patient subset. Published BraTS
> results come from multi-day runs on the full 1,251 patients, and the numbers below are
> correspondingly lower. Every figure in this repository was measured by the scripts in it —
> nothing is copied from a paper or estimated.

---

## Results

### Cross-validated study (all 1,251 patients, 2,000-iteration schedule)

5 folds × 3 training seeds per model, 60 runs. Every patient is scored only by a model that never trained on them (out-of-fold), then averaged over seeds. Dice is the mean over patients; **± is the spread between the three seeds** (the error bar the pilot below lacks). HD95 is the median over patients, in voxels.

| Model | Dice WT | Dice TC | Dice ET | HD95 WT | ET failed (Dice < 0.5) |
|---|---|---|---|---|---|
| nnU-Net-style U-Net | **0.900 ± 0.004** | **0.850 ± 0.005** | **0.796 ± 0.007** | **3.5** | 9% |
| V-Net | 0.896 ± 0.006 | 0.841 ± 0.003 | **0.796 ± 0.001** | 4.1 | 9% |
| SegResNet (MONAI) | 0.892 ± 0.003 | 0.843 ± 0.006 | 0.773 ± 0.013 | 4.1 | 10% |
| Baseline U-Net | 0.892 ± 0.001 | 0.789 ± 0.001 | 0.744 ± 0.010 | 4.1 | 12% |

- The baseline is clearly last on tumour core and enhancing tumour (about 0.06 and 0.05 Dice behind), far more than the seed spread. On whole tumour all four models are within 0.008.
- nnU-Net-style and V-Net tie on enhancing tumour (difference 0.0002); V-Net is slightly behind on the other two regions.
- p-values are tiny for almost every pair because 1,251 patients make small gaps significant. Read the size of the gap, not the p-value.
- Enhancing tumour on the smallest third of tumours is the weak spot for every model (Dice 0.69–0.76, against 0.77–0.82 on the largest third).
- This is the short schedule. Nine of the 60 runs were still improving at 2,000 iterations, so a 20,000-iteration comparison (15 + 20 further runs) is in progress and is **not** in this README yet.

### Single-split pilot (300 patients, one seed)

Held-out test set: **45 patients**, never seen during training or model selection. Dice is mean ± standard deviation **across patients** — it describes case-to-case variability, not a seed-to-seed error bar (one seed per config).

| Model | Params | Dice WT | Dice TC | Dice ET | HD95 WT (vox) | Inference |
|---|---|---|---|---|---|---|
| nnU-Net-style U-Net | 5.6M | **0.893 ± 0.105** | **0.821 ± 0.251** | 0.793 ± 0.211 | **10.7** | **0.52s** |
| V-Net | 7.8M | 0.890 ± 0.095 | 0.819 ± 0.225 | **0.809 ± 0.183** | 12.6 | 0.55s |
| Baseline U-Net | 5.6M | 0.890 ± 0.093 | 0.765 ± 0.228 | 0.755 ± 0.170 | 12.5 | 0.53s |

### Which differences are real

Per-patient Dice varies far more (σ ≈ 0.10–0.25) than the gap between models, so eyeballing the means above is not enough. Every config is evaluated on the *same* patients, so the comparison is **paired** — which removes between-patient variance and asks the question that matters: on a given patient, is one model better? Wilcoxon signed-rank is reported alongside the t-test because per-patient Dice is left-skewed and bounded at 1.

| Comparison | Region | Δ Dice | 95% CI | Wilcoxon p | Better on |
|---|---|---|---|---|---|
| nnU-Net-style U-Net vs Baseline U-Net | WT | +0.003 | [-0.007, +0.013] | **0.0098** | 32/45 |
|  | TC | +0.056 | [+0.020, +0.092] | **0.0000** | 39/45 |
|  | ET | +0.038 | [+0.004, +0.073] | **0.0000** | 40/45 |
| V-Net vs Baseline U-Net | WT | +0.000 | [-0.009, +0.009] | 0.561 | 27/45 |
|  | TC | +0.054 | [+0.028, +0.081] | **0.0000** | 38/45 |
|  | ET | +0.054 | [+0.039, +0.069] | **0.0000** | 42/45 |

**What this actually says.** The configuration bundle (per-modality z-scoring, Dice+CE, augmentation, deep supervision) buys **nothing measurable on whole tumour** — all three models sit within 0.003 of each other there — but a real **+0.04 to +0.05 on tumour core and enhancing tumour**. That is the sensible direction: whole tumour is large and high-contrast on FLAIR, so even a weak configuration finds it, and the harder small structures are where loss function and normalisation earn their keep. Reporting only the headline WT number would have hidden the entire effect.

The two strong configs are statistically indistinguishable from each other on this test set; with one seed apiece, the honest reading is a tie.

### Training cost

| Config | Iterations | Wall clock | Best val Dice |
|---|---|---|---|
| nnU-Net-style U-Net | 2000 | 8.3 min | 0.857 |
| V-Net | 2000 | 9.0 min | 0.853 |
| Baseline U-Net | 2000 | 7.9 min | 0.830 |

**Total training time: 25 minutes** on one RTX 4070 Laptop.

### Figures

**Per-patient Dice distribution**

![Per-patient Dice distribution](results/figures/dice_distribution.png)

**Baseline U-Net: worst / median / best test cases**

![Baseline U-Net: worst / median / best test cases](results/figures/qualitative_baseline_unet.png)

**nnU-Net-style: worst / median / best test cases**

![nnU-Net-style: worst / median / best test cases](results/figures/qualitative_nnunet_style.png)

**V-Net: worst / median / best test cases**

![V-Net: worst / median / best test cases](results/figures/qualitative_vnet.png)

**Training loss and validation Dice**

![Training loss and validation Dice](results/figures/training_curves.png)

---

## Test-time augmentation, ensembling and robustness

These results use the same three checkpoints and the same 45 test patients as the table above, so they
cost no extra training. The plain single-model rows reproduce that table exactly. Produced by
`scripts/evaluate_postproc.py` and `scripts/evaluate_robustness.py`. Raw output is in
`results/postproc_*` and `results/robustness_internal_*`.

### Inference-time improvements

| Variant | Dice WT | Dice TC | Dice ET | HD95 WT |
|---|---|---|---|---|
| nnU-Net-style U-Net | 0.893 | 0.821 | 0.793 | 10.7 |
| + 8-way mirror TTA | 0.897 | 0.826 | 0.808 | 10.2 |
| Ensemble of all three + TTA | **0.903** | **0.838** | **0.825** | **9.1** |

**TTA** gives a small gain on nearly every patient: +0.004 / +0.005 / +0.015. It is significant on all
three regions even after Bonferroni correction for the 45 comparisons (Wilcoxon p ≤ 0.0002).

**The ensemble with TTA** roughly doubles the mean gain: +0.010 / +0.017 / +0.032. It is less consistent,
improving ET on 32 of 45 patients. None of its gains survive the multiple-comparison correction
(p = 0.006 / 0.41 / 0.012). The bootstrap 95% CI on TC, −0.006 to +0.051, includes zero. With 45 test
patients this is a promising direction, not an established improvement.

**Suppressing small enhancing-tumour predictions did nothing.** With the threshold tuned on validation
patients only, the best setting was 0 voxels, i.e. switched off. The trick is often credited with a few
points of ET Dice, but these models do not produce the scattered false-positive ET it targets.

### Missing MRI sequences

Each sequence was removed from every test patient in turn, either blanked or replaced by the mean of the
other three. The comparison is against single-pass inference on the full input (no TTA on either side).

| Missing | Δ Dice WT | Δ Dice TC | Δ Dice ET |
|---|---|---|---|
| T1ce (blanked) | −0.045 | −0.383 | **−0.645** |
| T1ce (mean-filled) | −0.027 | −0.339 | −0.485 |
| FLAIR (blanked) | **−0.319** | −0.108 | −0.074 |
| FLAIR (mean-filled) | −0.224 | −0.098 | −0.061 |
| T2 (blanked) | −0.026 | −0.070 | −0.026 |
| T1 (blanked) | 0.000 | −0.007 | −0.016 |
| T1 (mean-filled) | −0.013 | −0.134 | −0.187 |

The model has learned the radiology. Enhancing tumour is defined by contrast uptake, and without T1ce
ET Dice collapses from 0.79 to 0.15. Whole tumour is mostly oedema, which is a FLAIR finding, and
without FLAIR WT drops by a third. T1 is close to redundant when blanked. Mean-filling T1 does more harm
than leaving it empty, because an imputed channel that looks like a real scan misleads the model more
than an obviously missing one. A deployed system should therefore detect a missing sequence and refuse,
not impute.

### Does the model know when it is wrong?

Per-case uncertainty is taken from the disagreement between the 8 TTA predictions. Its mutual-information
component correlates strongly with per-patient Dice: Spearman ρ = −0.71 (WT), −0.67 (TC), −0.65 (ET), all
p < 2×10⁻⁶. Plain predictive entropy does not (ρ ≈ −0.1 to −0.2, not significant), because it is dominated
by the boundary voxels every tumour has.

![Uncertainty maps for the two worst and two best test cases](results/figures/uncertainty_internal.png)

The two worst cases show this directly. Each has a false second lesion, which is the contralateral
failure mode described below, and that region lights up in the uncertainty map. The correctly found
lesions are uncertain only along their edges. This is usable signal for routing a case to a human
reviewer.

---

## Observed failure modes

Taken from the worst test cases in the figures above, not from speculation.

**Contralateral false positives.** The clearest failure (`BraTS2021_01482`, WT Dice 0.452) is not a
missed tumour — the real lesion is segmented reasonably well. The model additionally invented a
second lesion in the opposite hemisphere, where the ground truth has nothing. FLAIR hyperintensity
from non-tumour causes (small-vessel disease, gliosis, normal periventricular signal) looks similar
to oedema locally, and a `128³` patch does not always contain enough context to tell them apart.
A whole-brain consistency constraint, or simply more training data, would be the place to attack
this.

**Enhancing tumour is bimodal, not uniformly mediocre.** The per-patient distribution shows the
model either finds the enhancing core or largely misses it — the mean of ~0.79 is an average over
two modes, not a typical case. This is why the standard deviation on ET (0.21) is roughly double
that on whole tumour (0.10), and it is the strongest argument for reporting the distribution rather
than the mean alone.

**Boundary precision lags overlap.** HD95 of 10–13 voxels is high relative to published BraTS
results (~5–8). Dice rewards getting the bulk of a region right; HD95 punishes the worst boundary
excursion. The gap between the two is where the short training budget shows most clearly.

---

## What the model is asked to do

Four MRI sequences are acquired per patient. Each makes different tissue visible, and the tumour is
only separable when they are read together:

| Sequence | What it shows |
|---|---|
| FLAIR | Oedema — the swelling that spreads well beyond the tumour itself |
| T1 | Anatomy, the structural reference |
| T1ce | T1 with contrast agent; the active tumour takes up contrast and lights up |
| T2 | Additional soft-tissue contrast |

BraTS is **not scored per label**. It is scored on three *nested* regions, and the model is
evaluated the same way:

| Region | Composition | Clinical meaning |
|---|---|---|
| **WT** — whole tumour | labels 1 + 2 + 3 | Full extent of the disease |
| **TC** — tumour core | labels 1 + 3 | The tumour without surrounding oedema; what a surgeon targets |
| **ET** — enhancing tumour | label 3 | Actively growing tissue; the region that tracks treatment response |

ET is the smallest and hardest region, and it is where scores are lowest for every model here. That
is the expected ordering, not an anomaly — it is a few cm³ of tissue inside a 1.5-litre volume.

---

## Pipeline

```
brats2021_download_and_check.ipynb   Download 1,251 patients from Kaggle, verify all 5 files
          |                          per patient and every volume shape, write a manifest CSV
          v
scripts/build_cache.py               Crop to brain, remap label 4 -> 3, store float16 .npy
          |                          (~4 min for 300 patients; removes .nii.gz decompression
          v                           from the training loop, which otherwise starves the GPU)
scripts/train.py                     Patch-based training, AMP, cosine LR, full-volume validation
          |
          v
scripts/evaluate.py                  Sliding-window inference on held-out patients,
          |                          per-region Dice / HD95 / sensitivity / specificity
          v
scripts/make_figures.py              Training curves, Dice distributions, worst/median/best cases
```

### Design decisions that mattered

**Patch-based training.** A full volume is `4 × 240 × 240 × 155` — about 142 MB per sample in
float32. Training on whole volumes does not fit in 8 GB of VRAM at any usable batch size. The model
trains on `128³` patches and reassembles full predictions at inference with a sliding window.

**Tumour-biased patch sampling.** Tumour is roughly 2–4% of brain voxels. Uniformly random `128³`
patches would mostly contain no tumour at all, and a short run would spend its whole budget
learning to output zeros. Half of all sampled patches are centred on a tumour voxel.

**Gaussian-weighted window blending.** Voxels near a patch border are predicted with less
surrounding context, so overlapping windows are blended by distance from the patch centre rather
than averaged uniformly. Flat averaging leaves visible grid seams at patch boundaries.

**InstanceNorm, not BatchNorm.** Batch size is 2 at this patch size. BatchNorm statistics estimated
from two samples are noise.

**Dice + cross-entropy.** CE alone is dominated by the ~96% background voxels. The Dice term is
computed over foreground channels only.

**Splitting by patient.** Two patches from the same brain are near-duplicates. Splitting by patch
or by slice leaks the test set into training and inflates scores dramatically. The split here is by
patient, fixed by seed, and applied before anything else touches the data.

---

## The three configurations

`baseline_unet` and `nnunet_style` share the same architecture and differ only in preprocessing,
loss and augmentation, so the gap between them measures that **bundle** of choices. It is not an
attribution to any single one of them — separating those would take three more training runs, which
this compute budget does not cover. This is stated rather than presented as a per-factor ablation
that was not performed.

| Config | Architecture | Normalisation | Loss | Augmentation | Deep supervision |
|---|---|---|---|---|---|
| `baseline_unet` | 3D U-Net | min-max | CE only | none | no |
| `nnunet_style` | 3D U-Net | per-modality z-score | Dice + CE | flips, intensity jitter | yes |
| `vnet` | V-Net (residual) | per-modality z-score | Dice + CE | flips, intensity jitter | no |

**On the name `nnunet_style`:** this implements nnU-Net's *design principles* — patch-based
training, per-modality z-scoring over brain voxels, Dice+CE, deep supervision, aggressive
augmentation. It is **not** the [nnU-Net framework](https://github.com/MIC-DKFZ/nnUNet) and does not
use its self-configuration. Calling it "nnU-Net" would overstate what was done.

---

## Notebooks

Three notebooks, each a sequence of numbered steps. They are readable in order and none of
them contains logic the pipeline depends on — they import the same `src/` modules that
`scripts/` does.

### [`01_exploratory_analysis.ipynb`](notebooks/01_exploratory_analysis.ipynb)

Establishes the facts that justify every later design decision.

| Step | Measures | Decides |
|---|---|---|
| 1 | Cache contents and the patient-level split | That train/val/test share no patient |
| 2 | Class balance | Accuracy is unusable → Dice+CE, tumour-biased sampling |
| 3 | Tumour volume spread | Report distributions, not point estimates |
| 4 | Intensity per modality | Normalisation must be per-modality |
| 5 | One patient, all four modalities | Labels align with anatomy; T1ce carries the enhancing signal |
| 6 | — | Summarises which choice follows from which measurement |

### [`02_pipeline_walkthrough.ipynb`](notebooks/02_pipeline_walkthrough.ipynb)

Runs a single held-out patient through all seven stages, so the mechanics are visible rather
than buried in `scripts/train.py`.

| Step | Stage |
|---|---|
| 1 | Load a cached patient |
| 2 | Normalise intensities |
| 3 | Sample a training patch (and show the foreground bias working) |
| 4 | Build the network |
| 5 | One forward pass, including the deep-supervision outputs |
| 6 | Sliding-window inference over the full volume |
| 7 | Score it per region |

### [`03_results.ipynb`](notebooks/03_results.ipynb)

Reads the artefacts written by `evaluate.py` and `compare_configs.py`. Trains nothing,
re-runs no inference — so its numbers match the README by construction.

| Step | Question |
|---|---|
| 1 | What was measured, on how many patients |
| 2 | How the three configurations compare |
| 3 | Which differences survive a paired significance test |
| 4 | How much performance varies between patients |
| 5 | Did training converge, or was it still improving |
| 6 | Where the best model fails, and why |

---

## Tests

```bash
python -m pytest
```

79 tests over the metrics, pipeline, post-processing, NIfTI I/O and API. The metrics tests matter most: a wrong metric does
not crash, it quietly reports a plausible-looking number, and every result in this README
depends on those functions being correct. They cover the two bugs that were actually found
and fixed during development — a label-convention mismatch between prediction and target,
and an ensemble that voted globally instead of per voxel.

CI runs the suite on every push against CPU-only PyTorch.

---

## Reproducing this

```bash
# 1. Environment
python -m venv .venv
.venv/Scripts/activate           # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Data (~30 GB unpacked). Needs a Kaggle API token in ~/.kaggle/access_token
jupyter notebook brats2021_download_and_check.ipynb

# 3. Preprocessing cache (~4 min, ~10 GB)
python scripts/build_cache.py --n 300

# 4. Train all three configurations (~25 min total on an RTX 4070 Laptop)
ITERS=2000 ./scripts/run_all.sh

# 5. Evaluate on held-out patients and render figures
python scripts/evaluate.py
python scripts/compare_configs.py   # paired significance tests between configs
python scripts/make_figures.py
python scripts/update_readme.py     # regenerates the Results section above
```

Individual runs:

```bash
python scripts/train.py --config nnunet_style --iters 2000
python scripts/evaluate.py --configs nnunet_style --limit 10
```

### Reproducibility

| | |
|---|---|
| Seed | `42`, fixed across data split, patch sampling, and weight init |
| Split | By patient, deterministic from the seed — never by slice or patch |
| Hyperparameters | All in `src/config.py`; the full set is also written into each `logs/*_history.json` |
| Logged per run | Every hyperparameter, loss curve, validation curve, wall-clock time, GPU name |
| Test set | Held out; touched only by `scripts/evaluate.py`, never during training or model selection |

**What the ± means:** standard deviation **across test patients**, from a single training run. It
describes case-to-case variability. It is *not* a seed-to-seed error bar — only one seed was trained
per configuration, and claiming otherwise would misrepresent the experiment.

---

## Project layout

```
brats2021_download_and_check.ipynb   Data acquisition and integrity checking (1,251 patients)
notebooks/
  01_exploratory_analysis.ipynb      What the data is, and which design choices it forces
  02_pipeline_walkthrough.ipynb      One patient through all seven pipeline stages
  03_results.ipynb                   Measured results and significance; computes nothing new
src/
  config.py                          All hyperparameters and the three configuration definitions
  data.py                            Patient-level split, patch sampling from the cache
  preprocessing.py                   Brain cropping, per-modality normalisation, augmentation
  models.py                          3D U-Net (optional deep supervision), V-Net
  losses.py                          Dice+CE, deep-supervision wrapper
  metrics.py                         Region definitions, Dice, HD95, sensitivity/specificity
  inference.py                       Sliding-window inference (labels or probabilities), voting
  postprocess.py                     Mirror TTA, soft-vote ensembling, ET suppression, island removal
  uncertainty.py                     Entropy, mutual information, missing-sequence simulation
  nifti_io.py                        Raw NIfTI in/out in original space; BraTS 2021 and 2023 naming
  predictor.py                       One end-to-end predictor shared by export, API and MONAILabel
  checkpoint.py                      Checkpoint loading and discovery
  tracking.py                        Optional MLflow tracking (./mlruns file store unless MLFLOW_TRACKING_URI is set)
scripts/
  build_cache.py                     .nii.gz -> cropped float16 .npy
  train.py                           Training loop (--fold for CV, --mlflow)
  evaluate.py                        Test-set evaluation
  compare_configs.py                 Paired t-test / Wilcoxon between configurations
  make_figures.py                    Figures
  update_readme.py                   Regenerates the Results section from measured output
  run_all.sh                         Trains all three configurations
  run_cv_study.sh                    Configs x 5 folds x 3 seeds, resumable
  evaluate_cv.py                     Out-of-fold scores with seed and fold error bars
  evaluate_postproc.py               TTA / ensemble / ET-suppression ablation
  evaluate_robustness.py             Missing sequences, external data, uncertainty
  predict_folder.py                  Validation-server submission masks
  evaluate_predictions.py            Score external predictions (e.g. nnU-Net v2) with our metrics
  finetune_from_corrections.py       Fine-tune on clinician-corrected masks
nnunet/                              Official nnU-Net v2 on the same folds
serve/app.py                         FastAPI inference service
deploy/                              Cloud Run deploy, Cloud Build, GCP spot training VM
monailabel_app/                      3D Slicer / MONAILabel integration
Dockerfile, MODEL_CARD.md            Inference image, model card
tests/
  test_metrics.py                    Dice, HD95, region definitions, label conventions
  test_pipeline.py                   Normalisation, splitting, models, ensembling, inference
  test_extensions.py                 CV folds, TTA, post-processing, uncertainty, NIfTI, API
```

All notebooks are committed **with their outputs**, so they can be read on GitHub without
running anything.

---

## Using the trained model

Checkpoints are **not** committed (73 MB for the three). Run `scripts/run_all.sh` to regenerate
them — 25 minutes on a mid-range GPU — or train just the one you need with
`python scripts/train.py --config nnunet_style`.

```python
import torch
from src.config import NUM_CLASSES, get_device
from src.models import create_model
from src.data import load_case
from src.inference import predict_case
from src.metrics import evaluate_segmentation

device = get_device()
ckpt = torch.load("checkpoints/nnunet_style_best.pt", map_location=device, weights_only=False)
cfg = ckpt["settings"]

model = create_model(cfg["model"], base_channels=cfg["base_channels"],
                     deep_supervision=cfg["deep_supervision"],
                     num_classes=NUM_CLASSES, device=device)
model.load_state_dict(ckpt["model"])

img, seg = load_case("BraTS2021_00495")
pred = predict_case(model, img, normalization=cfg["normalization"], device=device)

print(evaluate_segmentation(pred, seg)["WT"])
print(f"whole-tumour volume: {(pred > 0).sum() / 1000:.1f} cm3")
```

---

## Limitations

These are the honest boundaries of what was done here. The first three apply to the **pilot
results above** (45 test patients); the 5-fold study described below is designed to remove them
and is still running, so none of its numbers appear in this README yet.

- **Compute-limited.** ~10 minutes of training per model on 210 patients. Published BraTS results
  come from days of training on the full set. The gap is budget, not method.
- **One seed per configuration** in the pilot. No seed-to-seed error bars, so small differences
  between configurations should not be over-read.
- **300 of 1,251 patients** were used in the pilot. The cross-validation study uses all 1,251.
- **No external validation.** Trained and tested within BraTS 2021 only. Performance on data from
  other scanners, protocols or populations is unmeasured, and medical imaging models are known to
  degrade across sites.
- **Not a clinical tool.** Research code, for research use only (see [Intended use](#intended-use)).
  No regulatory validation of any kind.
- **HD95 is undefined** when a region is empty in one mask but not the other; those cases are
  excluded from the HD95 average, and the count of contributing patients is recorded in
  `results/summary.json`.

## From experiment to study: what is built, what has been run

The code for each step below is written and covered by tests. Two of them have been run on the
original 300-patient split; their results are in the section above. **The rest have not been run,
and no number in this README comes from them.** Each row gives the command that produces the
missing numbers.

| Step | Built | Run? | Command |
|---|---|---|---|
| Full dataset, 5-fold CV × 3 seeds | `kfold_split`, `--fold`, resumable study runner, seed/fold/patient error bars | **Yes** for the 2,000-iteration schedule (60 runs, table above); 20,000-iteration runs in progress | `python scripts/build_cache.py --n 1251 && ./scripts/run_cv_study.sh && python scripts/evaluate_cv.py` |
| Official nnU-Net v2 reference | Export, **our exact folds** written to `splits_final.json`, label mapping back, scoring with our metrics | No (~12–24 GPU-h per fold) | `./nnunet/run_nnunet.sh` |
| SegResNet and Swin-UNETR (MONAI) | Two configs with identical preprocessing and budget | No | `CONFIGS="segresnet swin_unetr" ./scripts/run_cv_study.sh` |
| Official validation server | Raw NIfTI → original 240×240×155 space and affine, label 4 restored | No (needs your Synapse account) | `python scripts/predict_folder.py --input <val dir> --output submissions/val --checkpoints ... --tta` |
| TTA, ensembling, ET suppression | 8-way mirror TTA, soft voting, ET threshold tuned on **validation only**, paired Wilcoxon | **Yes**, 300-patient split | `python scripts/evaluate_postproc.py` |
| Robustness and uncertainty | Missing-sequence ablation (zero/mean fill), BraTS 2023 naming, entropy and mutual information, uncertainty-vs-Dice correlation | **Yes** on BraTS 2021; BraTS 2023 not yet | `python scripts/evaluate_robustness.py --checkpoint ... [--external-dir ...]` |
| MLOps | MLflow (`--mlflow`), FastAPI service, Dockerfile, Cloud Run deploy (auth required), CI image smoke test, [model card](MODEL_CARD.md) | Locally only; not deployed | `docker build -t brats-seg . && PROJECT=... ./deploy/cloudrun.sh` |
| Clinician in the loop | MONAILabel app for 3D Slicer; versioned fine-tuning on corrected masks with replay | No | see [`monailabel_app/main.py`](monailabel_app/main.py) |
| Paper | Outline, with every number tied to a result file | Writing waits on results | [`docs/paper_outline.md`](docs/paper_outline.md) |

GPU on GCP: `deploy/gcp_train_vm.sh` starts a spot L4/A100 VM. The VM runs one slice of the study, syncs
checkpoints to a bucket after each run, and shuts itself down. If it is pre-empted, re-creating it resumes
the study.

Still open: separating the bundled `nnunet_style` ablation into its individual factors.

---

## Data

The BraTS 2021 training data (1,251 patients) is released by the organisers of the BraTS challenge.
This repository does **not** redistribute it. It was downloaded here from an **unofficial** Kaggle
mirror (`dschettler8845/brats-2021-task1`), not from the organisers. Check the current licence and
terms on the official BraTS / TCIA pages before reusing the data, and obtain it from there.

If you use the data, the BraTS organisers ask for all three of these to be cited:

```bibtex
@article{baid2021rsna,
  title={The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification},
  author={Baid, Ujjwal and others},
  journal={arXiv preprint arXiv:2107.02314},
  year={2021}
}
@article{menze2015multimodal,
  title={The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)},
  author={Menze, Bjoern H. and others},
  journal={IEEE Transactions on Medical Imaging},
  volume={34}, number={10}, pages={1993--2024}, year={2015}
}
@article{bakas2017advancing,
  title={Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features},
  author={Bakas, Spyridon and others},
  journal={Scientific Data},
  volume={4}, pages={170117}, year={2017}
}
```

## Intended use

**Research use only.** This is not a medical device, has no regulatory clearance or approval, and
must not be used for diagnosis, treatment decisions or any other clinical purpose. Putting a
clinical intended purpose on it would make it a regulated medical device (EU MDR, Swiss MedDO).
See [docs/commercial-use.md](docs/commercial-use.md) for what can and cannot be done with the
code, data and weights.

## License

The **code** is MIT-licensed (see [LICENSE](LICENSE)). Trained **model weights** are not part of
that grant: they are derived from the BraTS data and are not committed here. Treat any weights as
research-only unless the data licence you obtained explicitly allows more.

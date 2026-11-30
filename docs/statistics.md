# Statistics used in the cross-validated study

This page defines every quantity reported by `scripts/study_status.py` and
`scripts/statistics_report.py`, and says what each one can and cannot show.
Run `python scripts/statistics_report.py` to regenerate `results/statistics_report.md`.

## 1. Metrics

For a region (WT, TC, ET) with predicted mask P and reference mask G (voxel sets):

    Dice(P, G) = 2 |P ∩ G| / (|P| + |G|)                       in [0, 1]

    HD95(P, G) = 95th percentile of { d(p, ∂G) : p ∈ ∂P } ∪ { d(g, ∂P) : g ∈ ∂G }

where ∂ is the surface and d is Euclidean distance in voxels. If exactly one of P and G is
empty, HD95 is undefined; the BraTS 2021 convention (a fixed penalty of 373.13) is applied so that
predicting or missing a region is never free. If both are empty, the patient is skipped for that
region.

## 2. Averaging and the unit of analysis

Folds are patient-level: every patient is in exactly one test fold, so each model has an
out-of-fold prediction for every patient, once per training seed s = 1..S.

- Patient score for a model: x_i = (1/S) Σ_s Dice_{i,s}.
- Model score: mean of x_i over the N patients.
- **Seed error bar**: the standard deviation, over seeds, of the per-seed mean Dice (S = 3). It
  measures training randomness only.
- **Patient spread** (σ of x_i, about 0.1 to 0.25) measures case difficulty. It is not an
  error bar on the mean.

The unit of analysis is the **patient**. Treating each (seed, patient) row as independent would
count every patient S times and make p-values far too small.

## 3. Comparing two models

For models A and B evaluated on the same patients, d_i = x_i(B) − x_i(A). Only (fold, seed) runs that
both models have finished are used.

**Mean difference**   Δ = (1/N) Σ d_i.

**Bootstrap CI.** Resample the N patients with replacement R times (default 10,000), compute Δ* for each
resample, and take the 2.5th and 97.5th percentiles. No normality assumption.

**Paired effect size.**   d_z = Δ / sd(d). About 0.2 is small, 0.5 medium, 0.8 large.

**Wilcoxon signed-rank test.** Rank |d_i| over the non-zero differences. With W⁺ the rank sum of
positive d_i and W⁻ of negative d_i, the test asks whether W⁺ and W⁻ are consistent with a
distribution of d symmetric around 0. It needs no normality, which matters because Dice is bounded at
1 and left-skewed. It tests the **rank asymmetry**, not the mean, so Δ ≈ 0 with a small p-value is
possible when one model wins on more patients but loses badly on a few.
The effect size is the **rank-biserial correlation**  r_rb = (W⁺ − W⁻) / (W⁺ + W⁻)  in [−1, 1].

## 4. Multiple comparisons: Holm

With m tests, sort the p-values p₍₁₎ ≤ … ≤ p₍ₘ₎. The adjusted value is

    p̃₍ₖ₎ = max_{j ≤ k} min(1, (m − j + 1) · p₍ⱼ₎)

It controls the probability of any false positive (family-wise error) and is uniformly more powerful
than Bonferroni. The report applies it across every row (comparison × region).

## 5. Why p-values are not enough here

1. **N is large.** With N = 1,251 a Dice gap of 0.002 can reach p < 1e-10. A p-value says whether a
   difference is detectable, not whether it matters. Read Δ and its interval against the seed
   error bar.
2. **Patient-level tests are optimistic.** They assume only the test patients vary. In fact each
   model was trained on overlapping data, so training-set variation is missing. The
   **Nadeau–Bengio correction** works from the K per-fold mean differences d̄_k:

       Var_corrected = ( 1/K + n_test/n_train ) · s²,     s² = sample variance of d̄_1..d̄_K

   with n_test/n_train = 1/(K−1) for K-fold CV, and a t interval with K−1 degrees of freedom. It
   needs K ≥ 3 folds, so it shows "n/a" until three folds of a comparison are finished. It is
   wider than the bootstrap interval, and it is the one to quote when claiming a model is better.

## 6. Claiming that two models are tied: TOST

"Not significantly different" is not evidence of equality. The two one-sided tests (TOST) procedure
takes a margin δ (default 0.01 Dice) and tests

    H₀: Δ ≤ −δ   and   H₀: Δ ≥ +δ

p = max of the two one-sided t-test p-values. If p < 0.05, the difference is inside ±δ
and the models can be called **equivalent at margin δ**. The margin is a judgement, not a
statistical quantity: justify it (for example by the seed error bar or by inter-rater variability) and
state it with the result.

## 7. Variance components

For each model and region, Dice_{i,s} is decomposed (two-way, no replication) into patient effect,
seed effect and the patient × seed remainder, and the standard deviation of each is reported. Case
difficulty (sd 0.1 to 0.2) dwarfs the seed effect (sd 0.001 to 0.013), which is why paired tests
over patients are needed and why the seed error bar is small next to the per-patient spread.

## 8. What is not in the statistics yet

- No mixed-effects model (Dice ~ model + (1 | patient) + (1 | seed)); `statsmodels` is not installed in
  the project environment.
- The long-schedule (L20k) comparison uses seed 42 only until stage C finishes, so it has no seed
  error bar and, until three folds finish, no Nadeau–Bengio interval.
- No external dataset: every number here is within BraTS 2021, so it says nothing about other
  scanners, sites or populations.

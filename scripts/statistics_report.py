"""Statistical report for the cross-validated study.

  python scripts/statistics_report.py [--margin 0.01] [--boot 10000] [--out results/statistics_report.md]

For every comparison the unit is the patient: only (fold, seed) runs both models have finished are
used, and each patient's seeds are averaged, so one patient is one pair. For each region it reports

  delta        mean Dice difference (other - reference)
  boot CI      95% percentile bootstrap over patients (no normality assumption)
  d_z          paired Cohen's d = mean(d) / sd(d)
  r_rb         rank-biserial correlation of the Wilcoxon test, in [-1, 1]
  p_W (Holm)   Wilcoxon signed-rank p, Holm-corrected across every row of the report
  NB CI        Nadeau-Bengio corrected 95% CI from the fold-level differences (accounts for models
               sharing training data across folds, which the patient-level p-values do not)
  equivalent?  TOST: is the difference inside +-margin Dice? Only then may two models be called tied.

The equations are written out in docs/statistics.md.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy import stats

from study_status import load_evals, _paired, REGIONS, REF


def bootstrap_ci(d, n_boot, rng, level=0.95):
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    pos, neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((pos - neg) / (pos + neg))


def tost_p(d, margin):
    """Paired TOST: H0 'difference outside +-margin'. Small p means equivalent."""
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_low = 1 - stats.t.cdf((d.mean() + margin) / se, n - 1)     # H0: mean <= -margin
    p_high = stats.t.cdf((d.mean() - margin) / se, n - 1)        # H0: mean >= +margin
    return float(max(p_low, p_high))


def nadeau_bengio_ci(d, folds, level=0.95):
    """CI for the mean difference from per-fold mean differences, with variance inflated by
    (1/K + n_test/n_train) instead of 1/K (Nadeau & Bengio 2003)."""
    df = pd.DataFrame({"d": d, "fold": folds})
    fd = df.groupby("fold")["d"].mean()
    K = len(fd)
    if K < 3:
        return None
    n_test_over_train = 1.0 / (K - 1)
    se = np.sqrt((1.0 / K + n_test_over_train) * fd.var(ddof=1))
    t = stats.t.ppf(0.5 + level / 2, K - 1)
    m = fd.mean()
    return float(m - t * se), float(m + t * se), K


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvals[i] * (m - rank)))
        adj[i] = running
    return adj


def comparisons(ev):
    """(label, A, B): B is compared with A, delta = B - A."""
    pairs = []
    scheds = sorted(set(ev.schedule))
    for sch in scheds:
        ref = (REF[0], sch)
        if ref not in set(zip(ev.config, ev.schedule)):
            continue
        for cfg in sorted(set(ev[ev.schedule == sch].config) - {REF[0]}):
            pairs.append((f"{cfg} vs {REF[0]} ({sch})", ref, (cfg, sch)))
    if "L2k" in scheds:
        for sch in [s for s in scheds if s != "L2k"]:
            for cfg in sorted(set(ev[ev.schedule == sch].config)):
                pairs.append((f"{cfg}: {sch} vs L2k", (cfg, "L2k"), (cfg, sch)))
    return pairs


def variance_components(ev, out):
    out.append("## Where does the variation come from?\n")
    out.append("One-way decomposition of per-(patient, seed) Dice for each model: variance of patient "
               "means (case difficulty), variance of seed means (training randomness) and the remainder "
               "(patient x seed interaction). Case difficulty dominates, which is why paired tests "
               "over patients are needed.\n")
    out.append("| Model | Schedule | Region | sd across patients | sd across seeds | sd interaction |")
    out.append("|---|---|---|---|---|---|")
    for (cfg, sch), g in ev.groupby(["config", "schedule"]):
        seeds = g.groupby("seed")["case_id"].nunique()
        if len(seeds) < 2:
            continue
        for r in REGIONS:
            piv = g.pivot_table(index="case_id", columns="seed", values=f"{r}_dice").dropna()
            if len(piv) < 10:
                continue
            grand = piv.values.mean()
            pat = piv.mean(axis=1).values
            sd_ = piv.mean(axis=0).values
            resid = piv.values - pat[:, None] - sd_[None, :] + grand
            out.append(f"| {cfg} | {sch} | {r} | {pat.std(ddof=1):.3f} | {sd_.std(ddof=1):.3f} | "
                       f"{resid.std(ddof=1):.3f} |")
    out.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=0.01, help="equivalence margin in Dice (TOST)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "statistics_report.md"))
    args = ap.parse_args()

    ev = load_evals(ROOT)
    if ev.empty:
        print("No evaluated runs yet.")
        return
    rng = np.random.default_rng(args.seed)
    fold_of = ev.drop_duplicates("case_id").set_index("case_id")["fold"]

    rows = []
    for label, A, B in comparisons(ev):
        PA, PB, n = _paired(ev, A, B)
        if n < 30:
            continue
        for r in REGIONS:
            d = (PB[f"{r}_dice"] - PA[f"{r}_dice"]).values
            lo, hi = bootstrap_ci(d, args.boot, rng)
            p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            sd = d.std(ddof=1)
            nb = nadeau_bengio_ci(d, fold_of.loc[PA.index].values)
            rows.append({"label": label, "region": r, "n": n, "delta": float(d.mean()),
                         "boot": (lo, hi), "dz": float(d.mean() / sd) if sd > 0 else 0.0,
                         "rrb": rank_biserial(d), "p": p, "nb": nb,
                         "tost": tost_p(d, args.margin)})
    adj = holm(np.array([x["p"] for x in rows])) if rows else []
    for x, a in zip(rows, adj):
        x["p_holm"] = float(a)

    out = [f"# Statistics report\n",
           f"Unit = patient (seeds averaged). Bootstrap: {args.boot} resamples of patients. "
           f"Equivalence margin: +-{args.margin} Dice. Holm correction over all {len(rows)} rows.\n",
           "## Pairwise comparisons\n",
           "| Comparison | Region | n | Δ Dice | 95% boot CI | d_z | r_rb | p_W (Holm) | NB 95% CI (folds) | "
           f"Equivalent (±{args.margin})? |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        nb = (f"[{x['nb'][0]:+.4f}, {x['nb'][1]:+.4f}]" if x["nb"] else "n/a")
        eq = "yes" if x["tost"] < 0.05 else "no"
        out.append(f"| {x['label']} | {x['region']} | {x['n']} | {x['delta']:+.4f} | "
                   f"[{x['boot'][0]:+.4f}, {x['boot'][1]:+.4f}] | {x['dz']:+.2f} | {x['rrb']:+.2f} | "
                   f"{x['p_holm']:.1e} | {nb} | {eq} (p={x['tost']:.3f}) |")
    out.append("")
    out.append("How to read it: a model is better only if the Δ is larger than the seed spread and the "
               "Nadeau-Bengio interval excludes 0; 'equivalent' needs the TOST test, not a large "
               "p-value. d_z around 0.2 is small, 0.5 medium, 0.8 large.\n")
    variance_components(ev, out)

    text = "\n".join(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")           # Windows consoles default to cp1252
    print(text)
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()

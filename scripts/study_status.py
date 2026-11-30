"""Live insight into the running study: not just "how far", but "how is it going".

  python scripts/study_status.py            # print report, write results/study_status.md
  python scripts/study_status.py --plots    # also write results/figures/study_curves.png

Sections
  1. Progress     current run, iteration, speed, ETA for the run and the whole queue
  2. Hardware     GPU temperature / load / memory, free disk and RAM
  3. Training health per finished run: still improving? peaked early? unstable?
                  how far the selection (val) score sits from the test score
  4. Leaderboard  per model and schedule: Dice and HD95 on out-of-fold patients,
                  seed-to-seed std, share of failed cases
  5. Paired comparisons against nnunet_style on identical (fold, seed, patient)
  6. Schedule effect  20k vs 2k iterations on identical patients
  7. Error analysis   Dice by tumour size, ET false positives on ET-free cases,
                      patients every model gets wrong
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import json
import re
import shutil
import subprocess
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

REGIONS = ["WT", "TC", "ET"]
REF = ("nnunet_style", "L2k")
RUN_RE = re.compile(r"^(?P<config>.+?)(?P<sched>_L\d+k)?_f(?P<fold>\d+)_s(?P<seed>\d+)$")
ITER_RE = re.compile(r"iter (\d+)/(\d+)\s+loss ([\d.na]+)\s+([\d.]+) it/s")
VAL_RE = re.compile(r"VAL iter (\d+)\s+WT ([\d.]+)\s+TC ([\d.]+)\s+ET ([\d.]+)\s+mean ([\d.]+)")


def parse_run(name):
    m = RUN_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    return {"config": d["config"], "schedule": (d["sched"] or "").lstrip("_") or "L2k",
            "fold": int(d["fold"]), "seed": int(d["seed"])}


def fmt_td(minutes):
    if minutes is None or not np.isfinite(minutes):
        return "?"
    return str(timedelta(minutes=round(minutes))).rsplit(":", 1)[0] + " h"


# ---------------------------------------------------------------- sources ---

def load_histories(root):
    rows = []
    for p in (root / "logs").glob("*_f*_s*_history.json"):
        meta = parse_run(p.stem.replace("_history", ""))
        if not meta:
            continue
        h = json.loads(p.read_text())
        rows.append({"run": p.stem.replace("_history", ""), **meta, "hist": h})
    return rows


HD95_PENALTY = 373.13   # BraTS 2021: HD95 when exactly one of prediction / reference is empty


def load_evals(root):
    files = sorted((root / "results" / "cv_runs").glob("*.csv"))
    if not files:
        return pd.DataFrame()
    ev = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # src/metrics.py leaves HD95 undefined (NaN) when one mask is empty, and a
    # plain mean then drops exactly the hallucinated or missed regions. Apply
    # the BraTS convention so over-predicting ET is no longer free.
    for r in REGIONS:
        if f"{r}_gt_vox" in ev:
            one_empty = (ev[f"{r}_gt_vox"] == 0) != (ev[f"{r}_pred_vox"] == 0)
            ev.loc[one_empty, f"{r}_hd95"] = HD95_PENALTY
    return ev


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,"
                              "memory.total,power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().split(", ")
        return {"temp": int(out[0]), "util": int(out[1]), "mem": int(out[2]), "mem_total": int(out[3]),
                "power": float(out[4])}
    except Exception:
        return None


def free_ram_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong)] + [(f"x{i}", ctypes.c_ulonglong) for i in range(5)]
        m = MS(); m.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail / 1e9
    except Exception:
        return None


# --------------------------------------------------------------- sections ---

def section_progress(root, out, hists):
    state_p = root / "results" / "study_state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    sys.path.insert(0, str(root / "scripts"))
    from study_runner import queue
    jobs = queue(list(state.get("stages", "ABC")))
    done_train = {h["run"] for h in hists}
    done_eval = {p.stem for p in (root / "results" / "cv_runs").glob("*.csv")}

    out.append("## 1. Progress\n")
    out.append(f"Runner status: **{state.get('status', 'not started')}** (updated {state.get('updated', '-')})\n")

    # Measured minutes per (config, schedule) for ETA; fall back to benchmark rates.
    train_min = {}
    for h in hists:
        train_min.setdefault((h["config"], h["schedule"]), []).append(h["hist"].get("train_minutes", np.nan))
    eval_min = 6.0
    bench_its = {"nnunet_style": 2.85, "segresnet": 2.25, "vnet": 2.6, "baseline_unet": 3.0}

    def est(job):
        key = (job["config"], "L2k" if job["iters"] == 2000 else f"L{job['iters'] // 1000}k")
        if key in train_min:
            return float(np.nanmedian(train_min[key]))
        return job["iters"] / bench_its.get(job["config"], 2.5) / 60 + 3

    cur = state.get("current")
    cur_line, cur_remaining = None, 0.0
    if cur and state.get("status") in ("training", "evaluating"):
        log = root / "logs" / "runs" / f"{cur['run']}.log"
        text = log.read_text(errors="ignore") if log.exists() else ""
        its = ITER_RE.findall(text)
        vals = VAL_RE.findall(text)
        if state["status"] == "training" and its:
            it, total, loss, rate = int(its[-1][0]), int(its[-1][1]), its[-1][2], float(its[-1][3])
            cur_remaining = (total - it) / max(rate, 1e-6) / 60 + eval_min
            cur_line = (f"Now: **{cur['run']}** training, iter {it}/{total} ({100 * it / total:.0f}%), "
                        f"loss {loss}, {rate:.2f} it/s, about {fmt_td(cur_remaining)} left in this run")
            if vals:
                v = vals[-1]
                best = max(float(x[4]) for x in vals)
                cur_line += f"; last val mean Dice {float(v[4]):.3f} (best so far {best:.3f})"
        elif state["status"] == "evaluating":
            m = re.findall(r"eval .*?: (\d+)/(\d+)", text)
            cur_line = f"Now: **{cur['run']}** evaluating on its test fold" + (
                f", {m[-1][0]}/{m[-1][1]} patients" if m else "")
            cur_remaining = eval_min
        else:
            cur_line = f"Now: **{cur['run']}** starting"
    if cur_line:
        out.append(cur_line + "\n")

    remaining = [j for j in jobs if j["run"] not in done_eval and (not cur or j["run"] != cur["run"])]
    eta = cur_remaining + sum(est(j) + (0 if j["run"] in done_train else 0) + eval_min for j in remaining)
    out.append("| Stage | Runs | Trained | Evaluated |")
    out.append("|---|---|---|---|")
    for st in sorted({j["stage"] for j in jobs}):
        js = [j for j in jobs if j["stage"] == st]
        out.append(f"| {st} | {len(js)} | {sum(j['run'] in done_train for j in js)} | "
                   f"{sum(j['run'] in done_eval for j in js)} |")
    finish = datetime.now() + timedelta(minutes=eta)
    out.append(f"\nEstimated time left for the whole queue: **{fmt_td(eta)}** "
               f"(finishing around {finish:%a %d %b %H:%M}). Estimates use measured run times once a "
               f"model has finished at least one run.\n")


def section_hardware(root, out):
    out.append("## 2. Hardware\n")
    g = gpu()
    if g:
        warn = " ⚠ hot" if g["temp"] >= 85 else ""
        out.append(f"GPU {g['temp']} °C{warn}, {g['util']}% busy, {g['mem']}/{g['mem_total']} MiB, "
                   f"{g['power']:.0f} W. ")
    disk = shutil.disk_usage(root).free / 1e9
    ram = free_ram_gb()
    out.append(f"Disk free {disk:.0f} GB" + (f", RAM free {ram:.1f} GB" if ram else "") + ".\n")


def section_health(out, hists, ev):
    out.append("## 3. Training health\n")
    if not hists:
        out.append("No finished runs yet.\n")
        return
    rows, flags = [], {"still improving": 0, "peaked early": 0, "unstable": 0}
    test_means = (ev.groupby("run")[[f"{r}_dice" for r in REGIONS]].mean().mean(axis=1)
                  if len(ev) else pd.Series(dtype=float))
    for h in sorted(hists, key=lambda x: (x["schedule"], x["config"], x["seed"], x["fold"])):
        H = h["hist"]
        vc = H.get("val_curve", [])
        lc = H.get("loss_curve", [])
        if not vc:
            continue
        means = [v["mean"] for v in vc]
        best_i = int(np.argmax(means))
        f = []
        if best_i == len(means) - 1 and len(means) > 2 and means[-1] - means[-2] > 0.005:
            f.append("still improving"); flags["still improving"] += 1
        if best_i < len(means) / 2 and means[-1] < max(means) - 0.02:
            f.append("peaked early"); flags["peaked early"] += 1
        losses = [x["loss"] for x in lc]
        if any(not np.isfinite(x) for x in losses) or (
                len(losses) > 4 and max(losses[3:]) > 1.5 * min(losses[:max(4, len(losses) // 2)]) and
                losses[-1] > losses[len(losses) // 2]):
            f.append("unstable"); flags["unstable"] += 1
        tm = test_means.get(h["run"], np.nan)
        rows.append({"run": h["run"], "min": H.get("train_minutes", np.nan),
                     "loss": losses[-1] if losses else np.nan, "best_val": max(means),
                     "best_at": vc[best_i]["iter"], "test": tm, "flags": ", ".join(f) or "ok"})
    df = pd.DataFrame(rows)
    out.append(f"{len(df)} runs finished. Flags: " + ", ".join(f"{k} {v}" for k, v in flags.items()) + ".\n")
    if flags["still improving"] > len(df) / 2:
        out.append("> Most runs were still improving at their last validation: the schedule is too "
                   "short for these models, which is what stage B (20k iterations) measures.\n")
    gap = (df["best_val"] - df["test"]).dropna()
    if len(gap) >= 3:
        rho = spearmanr(df.dropna()["best_val"], df.dropna()["test"])[0] if len(gap) > 3 else np.nan
        out.append(f"Selection score vs test: the best in-training validation Dice (10 patients) sits "
                   f"{gap.mean():+.3f} away from the test-fold Dice on average (positive = optimistic); across runs they correlate "
                   f"at Spearman ρ = {rho:.2f}. A large positive gap means checkpoint selection is "
                   f"optimistic because of the small validation sample.\n")
    tail = df.tail(12)
    out.append("Last 12 runs:\n")
    out.append("| Run | Min | Final loss | Best val | at iter | Test Dice (mean of 3) | Flags |")
    out.append("|---|---|---|---|---|---|---|")
    for r in tail.itertuples():
        out.append(f"| {r.run} | {r.min:.1f} | {r.loss:.3f} | {r.best_val:.3f} | {r.best_at} | "
                   f"{r.test:.3f} | {r.flags} |")
    out.append("")


def section_leaderboard(out, ev):
    out.append("## 4. Leaderboard (out-of-fold test patients)\n")
    if ev.empty:
        out.append("No evaluated runs yet.\n")
        return
    out.append("Dice is the mean over every evaluated (run, patient) pair. ± is the std of per-seed "
               "means over folds that every seed has finished, i.e. a real seed-to-seed error bar. "
               "'Failed' is the share of patients with Dice < 0.5.\n")
    out.append("| Model | Schedule | Runs | Patients | Dice WT | Dice TC | Dice ET | HD95 WT (median) | "
               "Failed ET |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    board = []
    for (cfg, sch), g in ev.groupby(["config", "schedule"]):
        cells = []
        for r in REGIONS:
            mean = g[f"{r}_dice"].mean()
            folds_all = set.intersection(*[set(x["fold"]) for _, x in g.groupby("seed")])
            per_seed = g[g["fold"].isin(folds_all)].groupby("seed")[f"{r}_dice"].mean()
            sd = f" ± {per_seed.std(ddof=1):.3f}" if len(per_seed) > 1 else ""
            cells.append(f"{mean:.3f}{sd}")
        board.append((g[["WT_dice", "TC_dice", "ET_dice"]].mean().mean(), cfg, sch, g, cells))
    for _, cfg, sch, g, cells in sorted(board, key=lambda b: -b[0]):
        out.append(f"| {cfg} | {sch} | {g['run'].nunique()} | {g['case_id'].nunique()} | "
                   + " | ".join(cells)
                   + f" | {g['WT_hd95'].median():.1f} | {100 * (g['ET_dice'] < 0.5).mean():.0f}% |")
    out.append("")


def _paired(ev, a, b):
    """Patient-level pairs. Only (fold, seed) runs both models have finished
    are used, then each patient's seeds are averaged, so one patient is one
    pair. Treating every (seed, patient) row as independent would count each
    patient three times and make p-values far too small."""
    A = ev[(ev.config == a[0]) & (ev.schedule == a[1])]
    B = ev[(ev.config == b[0]) & (ev.schedule == b[1])]
    runs = set(zip(A.fold, A.seed)) & set(zip(B.fold, B.seed))
    keep = lambda D: D[[fs in runs for fs in zip(D.fold, D.seed)]]
    num = lambda D: D.select_dtypes("number").drop(columns=["fold", "seed"], errors="ignore")
    A = num(keep(A).set_index("case_id")).groupby(level=0).mean()
    B = num(keep(B).set_index("case_id")).groupby(level=0).mean()
    common = A.index.intersection(B.index)
    return A.loc[common], B.loc[common], len(common)


def section_paired(out, ev):
    out.append("## 5. Paired comparisons vs nnunet_style (2k)\n")
    if ev.empty:
        out.append("Nothing to compare yet.\n")
        return
    out.append("Pairs are patients: matched (fold, seed) runs, seeds averaged per patient. "
               "Δ = other − reference. Wilcoxon over patients, Holm-corrected across every row "
               "and region in this table. With ~1,251 patients tiny differences become "
               "significant, so read Δ, not just p.\n")
    out.append("| Model | Schedule | Pairs | Δ WT | Δ TC | Δ ET | Better on (ET) | p WT | p TC | p ET |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for cfg, sch in sorted(set(zip(ev.config, ev.schedule)) - {REF}):
        A, B, n = _paired(ev, REF, (cfg, sch))
        if n < 10:
            continue
        ds, ps = [], []
        for r in REGIONS:
            d = B[f"{r}_dice"] - A[f"{r}_dice"]
            ds.append(d.mean())
            ps.append(wilcoxon(d).pvalue if (d != 0).any() else 1.0)
        dET = B["ET_dice"] - A["ET_dice"]
        rows.append((cfg, sch, n, ds, ps, int((dET > 0).sum())))
    # Holm step-down over every p-value in the table.
    flat = sorted((p, i, j) for i, row in enumerate(rows) for j, p in enumerate(row[4]))
    adj, running = {}, 0.0
    for k, (p, i, j) in enumerate(flat):
        running = max(running, min(1.0, p * (len(flat) - k)))
        adj[(i, j)] = running
    for i, (cfg, sch, n, ds, ps, better) in enumerate(rows):
        out.append(f"| {cfg} | {sch} | {n} | " + " | ".join(f"{x:+.4f}" for x in ds)
                   + f" | {better}/{n} | " + " | ".join(f"{adj[(i, j)]:.1e}" for j in range(3)) + " |")
    out.append("")


def section_schedule(out, ev):
    out.append("## 6. Does training longer help? (20k vs 2k iterations)\n")
    longs = sorted({c for c, s in zip(ev.config, ev.schedule) if s != "L2k"}) if len(ev) else []
    if not longs:
        out.append("No long-schedule runs evaluated yet (stage B).\n")
        return
    out.append("| Model | Pairs | Δ WT | Δ TC | Δ ET | Δ HD95 WT (median) |")
    out.append("|---|---|---|---|---|---|")
    for cfg in longs:
        A, B, n = _paired(ev, (cfg, "L2k"), (cfg, "L20k"))
        if n < 10:
            continue
        out.append(f"| {cfg} | {n} | " + " | ".join(f"{(B[f'{r}_dice'] - A[f'{r}_dice']).mean():+.4f}"
                                                  for r in REGIONS)
                   + f" | {(B['WT_hd95'] - A['WT_hd95']).median():+.1f} |")
    out.append("")


def section_errors(out, ev):
    out.append("## 7. Error analysis\n")
    if ev.empty:
        out.append("Nothing evaluated yet.\n")
        return
    e = ev.copy()
    q = e.drop_duplicates("case_id")["WT_gt_vox"].quantile([1 / 3, 2 / 3]).values
    e["size"] = pd.cut(e["WT_gt_vox"], [-1, q[0], q[1], np.inf], labels=["small", "medium", "large"])
    out.append(f"**By tumour size** (whole-tumour volume tertiles: < {q[0] / 1000:.0f} ml, "
               f"{q[0] / 1000:.0f}–{q[1] / 1000:.0f} ml, > {q[1] / 1000:.0f} ml). Mean Dice ET:\n")
    piv = e.groupby(["config", "schedule", "size"], observed=True)["ET_dice"].mean().unstack()
    out.append("| Model | Schedule | small | medium | large |")
    out.append("|---|---|---|---|---|")
    for (cfg, sch), row in piv.iterrows():
        out.append(f"| {cfg} | {sch} | " + " | ".join(f"{row.get(s, np.nan):.3f}"
                                                     for s in ["small", "medium", "large"]) + " |")
    no_et = e[e["ET_gt_vox"] == 0]
    if len(no_et):
        fp = no_et.groupby(["config", "schedule"]).apply(lambda g: (g["ET_pred_vox"] > 0).mean(),
                                                         include_groups=False)
        out.append(f"\n**Patients with no enhancing tumour** ({no_et['case_id'].nunique()} so far). BraTS "
                   f"scores any predicted ET voxel there as Dice 0. Share of runs predicting some ET: "
                   + ", ".join(f"{c} ({s}) {100 * v:.0f}%" for (c, s), v in fp.items()) + ".\n")
    hard = e.groupby("case_id").agg(models=("config", "nunique"), wt=("WT_dice", "mean"),
                                    et=("ET_dice", "mean"), vol=("WT_gt_vox", "first"))
    hard = hard[hard.models >= 2].sort_values("wt").head(5)
    if len(hard):
        out.append("**Hardest patients** (lowest mean WT Dice across every model and seed):\n")
        out.append("| Patient | Models seen | Mean WT | Mean ET | Tumour ml |")
        out.append("|---|---|---|---|---|")
        for cid, r in hard.iterrows():
            out.append(f"| {cid} | {int(r.models)} | {r.wt:.3f} | {r.et:.3f} | {r.vol / 1000:.0f} |")
    out.append("")


def plots(root, hists):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    by = {}
    for h in hists:
        by.setdefault((h["config"], h["schedule"]), []).append(h["hist"])
    for (cfg, sch), hs in sorted(by.items()):
        for ax, key, field in ((axes[0], "loss_curve", "loss"), (axes[1], "val_curve", "mean")):
            curves = [pd.Series({p["iter"]: p[field] for p in hh.get(key, [])}) for hh in hs]
            df = pd.concat(curves, axis=1)
            line, = ax.plot(df.index, df.mean(axis=1), label=f"{cfg} {sch} (n={len(hs)})")
            ax.fill_between(df.index, df.min(axis=1), df.max(axis=1), alpha=0.15, color=line.get_color())
    axes[0].set(title="Training loss (mean, min-max band)", xlabel="iteration", yscale="log")
    axes[1].set(title="In-training validation Dice (mean of 3 regions)", xlabel="iteration")
    for ax in axes:
        ax.set_xscale("log"); ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p = root / "results" / "figures" / "study_curves.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=110)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)

    hists = load_histories(root)
    ev = load_evals(root)
    out = [f"# Study status, {datetime.now():%Y-%m-%d %H:%M}\n"]
    section_progress(root, out, hists)
    section_hardware(root, out)
    section_health(out, hists, ev)
    section_leaderboard(out, ev)
    section_paired(out, ev)
    section_schedule(out, ev)
    section_errors(out, ev)
    if args.plots and hists:
        out.append(f"Curves: `{plots(root, hists).relative_to(root)}`\n")
    text = "\n".join(out)
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "study_status.md").write_text(text, encoding="utf-8")
    # Windows consoles default to cp1252, which cannot print ρ, Δ, ±.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    main()

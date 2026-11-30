"""Run the cross-validation study unattended on one local GPU.

  python scripts/study_runner.py                 # all stages, in order
  python scripts/study_runner.py --stages A      # only stage A
  python scripts/study_runner.py --dry-run       # print the queue and exit

Stages (fixed in advance, so no stage depends on test-fold results):
  A  baseline_unet, nnunet_style, vnet, segresnet x 5 folds x 3 seeds, 2,000 iters
     (the README budget: a matched-budget comparison with seed error bars)
  B  nnunet_style, segresnet, vnet x 5 folds x seed 42, 20,000 iters (long
     schedule; three models so the 2k ranking can be checked at 20k)
  C  nnunet_style, segresnet at 20,000 iters for seeds 43 and 44

Order is seed -> fold -> config, so after every block of configs there is a
complete paired comparison on one fold, and live results stay balanced.

For every run: train (stdout to logs/runs/<run>.log), then evaluate on its
own test fold (results/cv_runs/<run>.csv). Finished work is detected from
those files, so the runner can be stopped and restarted at any time.

While it runs it keeps Windows from sleeping (no system settings changed),
pauses between runs if the GPU is above 85 C, and stops cleanly if a STOP
file appears in the repo root or free disk drops below 5 GB.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import ctypes
import json
import shutil
import subprocess
import time
from datetime import datetime

PY = sys.executable
LOG_DIR = ROOT / "logs" / "runs"
EVAL_DIR = ROOT / "results" / "cv_runs"
STATE = ROOT / "results" / "study_state.json"
STOP_FILE = ROOT / "STOP"

FOLDS = [0, 1, 2, 3, 4]
# Per-model training flags. SegResNet's cuDNN autotuned kernels sit close to
# the 8 GB VRAM limit; one run degraded from 2.3 to 0.9 it/s as memory spilled.
EXTRA_ARGS = {"segresnet": ["--no-cudnn-benchmark"]}
STAGES = {
    "A": {"iters": 2000, "suffix": "", "seeds": [42, 43, 44],
          "configs": ["nnunet_style", "segresnet", "vnet", "baseline_unet"], "val_every": 250},
    "B": {"iters": 20000, "suffix": "_L20k", "seeds": [42],
          "configs": ["nnunet_style", "segresnet", "vnet"], "val_every": 1000},
    "C": {"iters": 20000, "suffix": "_L20k", "seeds": [43, 44],
          "configs": ["nnunet_style", "segresnet"], "val_every": 1000},
}


def queue(stages):
    jobs = []
    for st in stages:
        s = STAGES[st]
        for seed in s["seeds"]:
            for fold in FOLDS:
                for cfg in s["configs"]:
                    run = f"{cfg}{s['suffix']}_f{fold}_s{seed}"
                    jobs.append({"stage": st, "run": run, "config": cfg, "fold": fold,
                                 "seed": seed, "iters": s["iters"], "tag": f"{s['suffix']}_f{fold}_s{seed}",
                                 "val_every": s["val_every"]})
    return jobs


def keep_awake(on=True):
    """Ask Windows not to sleep while this process lives (no settings changed)."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def write_state(**kw):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    try:
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
    except (json.JSONDecodeError, OSError):
        state = {}                                   # a corrupt state file must not stop the study
    state.update(kw, updated=datetime.now().isoformat(timespec="seconds"))
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG_DIR / "_runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd, log_path):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        # CREATE_NO_WINDOW: training runs must never open a console window on the desktop.
        return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="ABC")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = queue(list(args.stages))
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        for j in jobs:
            print(j["stage"], j["run"], j["iters"])
        print(f"{len(jobs)} runs")
        return

    keep_awake(True)
    write_state(status="running", total_runs=len(jobs), stages=args.stages, pid=__import__("os").getpid())
    log(f"runner started: {len(jobs)} runs in stages {args.stages}")
    failures = 0
    try:
        for i, j in enumerate(jobs, 1):
            if STOP_FILE.exists():
                log("STOP file found; stopping before the next run")
                write_state(status="stopped")
                return
            free_gb = shutil.disk_usage(ROOT).free / 1e9
            if free_gb < 5:
                log(f"only {free_gb:.1f} GB free; stopping")
                write_state(status="stopped: disk")
                return
            t = gpu_temp()
            while t is not None and t > 85:
                log(f"GPU at {t} C; cooling down")
                write_state(status=f"cooling ({t} C)")
                time.sleep(60)
                t = gpu_temp()

            ckpt = ROOT / "checkpoints" / f"{j['run']}_best.pt"
            hist = ROOT / "logs" / f"{j['run']}_history.json"
            eval_csv = EVAL_DIR / f"{j['run']}.csv"
            run_log = LOG_DIR / f"{j['run']}.log"

            if not (ckpt.exists() and hist.exists()):
                write_state(status="training", current=j, index=i)
                log(f"[{i}/{len(jobs)}] train {j['run']} ({j['iters']} iters)")
                t0 = time.time()
                cmd = [PY, "-u", "scripts/train.py", "--config", j["config"],
                       "--fold", str(j["fold"]), "--seed", str(j["seed"]),
                       "--iters", str(j["iters"]), "--tag", j["tag"],
                       "--val-every", str(j["val_every"]), "--workers", str(args.workers),
                       "--mlflow"] + EXTRA_ARGS.get(j["config"], [])
                rc = run_cmd(cmd, run_log)
                if rc != 0 or not (ckpt.exists() and hist.exists()):
                    log(f"  FAILED (exit {rc}); retrying once; see {run_log}")
                    rc = run_cmd(cmd, run_log)
                if rc != 0 or not (ckpt.exists() and hist.exists()):
                    failures += 1
                    log(f"  FAILED again (exit {rc}); skipping this run")
                    if failures >= 3:
                        log("3 consecutive failures; stopping so it can be looked at")
                        write_state(status="stopped: failures")
                        return
                    continue
                log(f"  trained in {(time.time() - t0) / 60:.1f} min")

            if not eval_csv.exists():
                write_state(status="evaluating", current=j, index=i)
                log(f"[{i}/{len(jobs)}] evaluate {j['run']}")
                cmd = [PY, "-u", "scripts/eval_run.py", "--checkpoint", str(ckpt)]
                rc = run_cmd(cmd, run_log)
                if rc != 0:
                    log(f"  evaluation FAILED (exit {rc}); retrying once; see {run_log}")
                    rc = run_cmd(cmd, run_log)
                if rc != 0:
                    failures += 1
                    log("  evaluation FAILED again; skipping")
                    if failures >= 3:
                        log("3 consecutive failures; stopping so it can be looked at")
                        write_state(status="stopped: failures")
                        return
                    continue
            failures = 0                                 # count consecutive failures only
        log("all runs finished")
        write_state(status="finished", current=None)
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()

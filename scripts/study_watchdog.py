"""Restart the study runner if it dies (sleep, crash, reboot of the process).

  python scripts/study_watchdog.py            # loop forever, check every 5 minutes

It never restarts the runner when the study finished, when it stopped on purpose
(STOP file, low disk, repeated failures), or when a STOP file exists. The runner is
resumable, so a restart only loses the run that was in progress.
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "results" / "study_state.json"
LOG = ROOT / "logs" / "runs" / "_watchdog.log"
CHECK_EVERY = 300


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def pythonw():
    # pythonw.exe is the windowless interpreter; the runner must not get a console window.
    exe = Path(sys.executable)
    cand = exe.with_name("pythonw.exe")
    return str(cand if cand.exists() else exe)


def alive(pid):
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=30,
                             creationflags=NO_WINDOW).stdout
        return f'"{pid}"' in out
    except Exception:
        return True                                   # cannot tell: do not start a second runner


def relaunch():
    cmd = f'"{pythonw()}" -u scripts\\study_runner.py'
    ps = ("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
          f"-Arguments @{{CommandLine='{cmd}'; CurrentDirectory='{ROOT}'}}; $r.ReturnValue")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True, timeout=60,
                         creationflags=NO_WINDOW).stdout.strip()
    log(f"relaunched runner (return value {out})")


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("watchdog started")
    while True:
        try:
            state = json.loads(STATE.read_text())
        except Exception:
            state = {}
        status = str(state.get("status", ""))
        done = status == "finished" or status.startswith("stopped")
        if done or (ROOT / "STOP").exists():
            log(f"nothing to do (status: {status or 'unknown'}); watchdog exiting")
            return
        pid = state.get("pid")
        if pid and not alive(pid):
            log(f"runner pid {pid} is gone (status was '{status}')")
            relaunch()
            time.sleep(60)                            # let it write its new pid
        time.sleep(CHECK_EVERY)


if __name__ == "__main__":
    main()

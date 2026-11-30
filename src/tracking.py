"""Experiment tracking. MLflow when it is installed and enabled, no-op otherwise.

Kept optional so the core pipeline and CI never depend on a tracking server.
Enable with `--mlflow` on train.py. Runs go to MLFLOW_TRACKING_URI when it is
set, otherwise to a file store at <repo>/mlruns (view with
`MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns`).
The file store replaces MLflow's default SQLite backend, which needs
SQLAlchemy's compiled extensions; some machines block those (e.g. Windows
Application Control). A tracking failure never stops training: it is reported
once and the run continues untracked.
"""
import os
from pathlib import Path

DEFAULT_MLRUNS = Path(__file__).resolve().parent.parent / "mlruns"


def _warn(msg):
    print(f"WARNING: MLflow tracking disabled, training continues untracked: {msg}",
          flush=True)


class _NullRun:
    def log_params(self, params): pass
    def log_metrics(self, metrics, step=None): pass
    def log_artifact(self, path): pass
    def set_tags(self, tags): pass
    def end(self, status="FINISHED"): pass


class _MlflowRun:
    def __init__(self, mlflow, experiment, run_name):
        self.mlflow = mlflow
        self.active = True
        mlflow.set_experiment(experiment)
        self.run = mlflow.start_run(run_name=run_name)

    def _call(self, fn, *args, **kwargs):
        # After the first logging error, stop talking to MLflow for this run.
        if not self.active:
            return
        try:
            fn(*args, **kwargs)
        except Exception as e:
            self.active = False
            _warn(f"{type(e).__name__}: {e}")
            try:
                self.mlflow.end_run(status="FAILED")
            except Exception:
                pass

    def log_params(self, params):
        # MLflow param values are strings capped at 500 chars.
        self._call(self.mlflow.log_params,
                   {k: str(v)[:500] for k, v in _flatten(params).items()})

    def log_metrics(self, metrics, step=None):
        self._call(self.mlflow.log_metrics,
                   {k: float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path):
        if path and os.path.exists(path):
            self._call(self.mlflow.log_artifact, str(path))

    def set_tags(self, tags):
        self._call(self.mlflow.set_tags, tags)

    def end(self, status="FINISHED"):
        self._call(self.mlflow.end_run, status=status)
        self.active = False


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def start_run(enabled, experiment="brats2021", run_name=None):
    if not enabled:
        return _NullRun()
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed; tracking disabled (pip install mlflow)", flush=True)
        return _NullRun()
    try:
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            # MLflow 3 keeps the file store behind an explicit opt-in.
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            mlflow.set_tracking_uri(DEFAULT_MLRUNS.as_uri())
        return _MlflowRun(mlflow, experiment, run_name)
    except Exception as e:  # ImportError from a blocked DLL lands here too
        _warn(f"{type(e).__name__}: {e}")
        try:
            mlflow.end_run(status="FAILED")
        except Exception:
            pass
        return _NullRun()

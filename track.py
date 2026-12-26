"""Writes every reported number to MLflow (mlflow_report.db) and to one small file per run in runs/."""
import json
import os
import time
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"], os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "true", "1"
import mlflow  # noqa: E402

HERE = Path(__file__).resolve().parent
SMOKE = bool(os.environ.get("SMOKE"))
OUT = HERE / ("runs_smoke" if SMOKE else "runs")
OUT.mkdir(exist_ok=True)
mlflow.set_tracking_uri(f"sqlite:///{HERE / ('mlflow_smoke.db' if SMOKE else 'mlflow_report.db')}")
for _wait in range(10):                  # two scripts may create the database at the same moment
    try:
        mlflow.set_experiment("two_stage_recommender")
        break
    except Exception:
        time.sleep(3)


def log(name, metrics, params=None):
    """Logs one run and returns its six-character ID."""
    metrics = {k: float(v) for k, v in metrics.items()}
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_metrics({k.replace("%", "pct"): v for k, v in metrics.items()})
        if params:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        run_id = run.info.run_id[:6]
    part = OUT / f"{name}.json"          # one file per run, so scripts can run at the same time
    part.write_text(json.dumps(dict(run=run_id, metrics=metrics, params=params or {}), indent=1, default=str))
    return run_id


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())

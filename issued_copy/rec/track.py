"""MLflow logging. Every reported number carries the run ID returned here."""
import contextlib
import os

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # must be set before the import
import mlflow  # noqa: E402


def init(uri, experiment):
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


@contextlib.contextmanager
def run(name, params=None, tags=None):
    with mlflow.start_run(run_name=name, tags=tags) as r:
        if params:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        yield r.info.run_id


def log(metrics):
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

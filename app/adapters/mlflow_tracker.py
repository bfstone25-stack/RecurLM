"""
MLflow experiment tracker.
All public functions are safe to call outside an active run context —
they open their own run, log, and close it.
"""
import os
import threading
from contextlib import contextmanager

import mlflow

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "titans-plus-plus")

mlflow.set_tracking_uri(TRACKING_URI)


@contextmanager
def run(run_name: str | None = None, tags: dict[str, str] | None = None):
    """Context manager for training / eval runs."""
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as active_run:
        yield active_run


def log_decode_step(
    said_mean_iterations: float,
    moe_entropy: float,
    moe_lb_loss: float,
    ltm_size: int,
    exec_loss: float,
    mm_losses: dict[str, float],
) -> None:
    """
    Log one decode step to MLflow.
    Opens and closes its own run — safe to call from inference path.
    Runs in a background thread so it never blocks the response.
    """
    def _log():
        try:
            mlflow.set_tracking_uri(TRACKING_URI)
            mlflow.set_experiment(EXPERIMENT)
            with mlflow.start_run(run_name="decode-step"):
                mlflow.log_metrics({
                    "said_mean_iterations": said_mean_iterations,
                    "moe_entropy":          moe_entropy,
                    "moe_lb_loss":          moe_lb_loss,
                    "ltm_size":             float(ltm_size),
                    "exec_loss":            exec_loss,
                    **{f"mm_{k}": v for k, v in mm_losses.items()},
                })
        except Exception:
            pass  # never block inference for telemetry

    threading.Thread(target=_log, daemon=True).start()


def log_benchmark(benchmark: str, accuracy: float, em: float) -> None:
    mlflow.set_experiment(EXPERIMENT)
    mlflow.log_metrics({f"{benchmark}_accuracy": accuracy, f"{benchmark}_em": em})


def register_model(model_path: str, name: str = "titans-plus-plus") -> None:
    mlflow.register_model(model_uri=model_path, name=name)

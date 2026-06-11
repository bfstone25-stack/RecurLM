"""
Airflow DAG: Weekly Titans++ Champion-Challenger model promotion.

Flow:
  1. Pull latest Staging model from MLflow registry
  2. Run benchmark evaluation (GSM8K, MATH, Needle@1M, VQAv2)
  3. Compare against current Production champion
  4. Promote to Production if challenger wins on ≥3/4 benchmarks
  5. Archive old champion
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

BENCHMARKS = ["gsm8k", "math", "needle_1m", "vqav2"]
PROMOTE_THRESHOLD = 3  # must win this many benchmarks to promote

default_args = {
    "owner": "titans-team",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}


def _load_challenger(**ctx):
    import mlflow
    import os
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))
    client = mlflow.MlflowClient()
    versions = client.get_latest_versions("titans-plus-plus", stages=["Staging"])
    if not versions:
        raise ValueError("No Staging model found in MLflow registry")
    ctx["ti"].xcom_push(key="challenger_version", value=versions[0].version)


def _run_benchmarks(**ctx):
    import subprocess
    import json
    version = ctx["ti"].xcom_pull(key="challenger_version")
    results = {}
    for bench in BENCHMARKS:
        out = subprocess.check_output(
            ["python", "scripts/run_benchmark_eval.py", "--benchmark", bench,
             "--model-version", version],
            text=True,
        )
        results[bench] = json.loads(out.strip())
    ctx["ti"].xcom_push(key="challenger_results", value=results)


def _compare_and_decide(**ctx):
    import mlflow
    import os
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))
    client = mlflow.MlflowClient()

    challenger = ctx["ti"].xcom_pull(key="challenger_results")
    prod_versions = client.get_latest_versions("titans-plus-plus", stages=["Production"])

    if not prod_versions:
        # No champion yet — promote immediately
        ctx["ti"].xcom_push(key="should_promote", value=True)
        return "promote_model"

    # Load champion benchmark results from MLflow tags
    champion_run = client.get_run(prod_versions[0].run_id)
    wins = 0
    for bench in BENCHMARKS:
        champ_score = float(champion_run.data.metrics.get(f"{bench}_accuracy", 0))
        chal_score = challenger.get(bench, {}).get("accuracy", 0)
        if chal_score > champ_score:
            wins += 1

    if wins >= PROMOTE_THRESHOLD:
        ctx["ti"].xcom_push(key="should_promote", value=True)
        return "promote_model"
    else:
        ctx["ti"].xcom_push(key="should_promote", value=False)
        return "keep_champion"


def _promote_model(**ctx):
    import mlflow
    import os
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))
    client = mlflow.MlflowClient()
    version = ctx["ti"].xcom_pull(key="challenger_version")

    # Archive old champion
    for v in client.get_latest_versions("titans-plus-plus", stages=["Production"]):
        client.transition_model_version_stage("titans-plus-plus", v.version, "Archived")

    # Promote challenger
    client.transition_model_version_stage("titans-plus-plus", version, "Production")
    print(f"[ModelPromotion] v{version} → Production")


with DAG(
    dag_id="titans_model_promotion",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule_interval="0 3 * * 1",  # Every Monday 03:00 UTC
    catchup=False,
    tags=["titans", "mlops"],
) as dag:

    load_challenger = PythonOperator(
        task_id="load_challenger", python_callable=_load_challenger
    )
    run_benchmarks = PythonOperator(
        task_id="run_benchmarks", python_callable=_run_benchmarks
    )
    decide = BranchPythonOperator(
        task_id="compare_and_decide", python_callable=_compare_and_decide
    )
    promote = PythonOperator(task_id="promote_model", python_callable=_promote_model)
    keep = EmptyOperator(task_id="keep_champion")

    load_challenger >> run_benchmarks >> decide >> [promote, keep]

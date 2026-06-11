"""
Airflow DAG: Daily Titans++ ETL pipeline.
Runs: text tokenization → image preprocessing → audio processing → shard writing → manifest update.
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "titans-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
}

with DAG(
    dag_id="titans_daily_etl",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule_interval="0 2 * * *",  # 02:00 UTC daily
    catchup=False,
    tags=["titans", "etl"],
) as dag:

    def preprocess_text():
        from app.etl.preprocess_text import run
        run()

    def preprocess_images():
        from app.etl.preprocess_images import run
        run()

    def preprocess_audio():
        from app.etl.preprocess_audio import run
        run()

    def write_shards():
        from app.etl.shard_writer import run
        run()

    def update_manifests():
        from app.etl.manifests import run
        run()

    t_text = PythonOperator(task_id="preprocess_text", python_callable=preprocess_text)
    t_img = PythonOperator(task_id="preprocess_images", python_callable=preprocess_images)
    t_aud = PythonOperator(task_id="preprocess_audio", python_callable=preprocess_audio)
    t_shard = PythonOperator(task_id="write_shards", python_callable=write_shards)
    t_manifest = PythonOperator(task_id="update_manifests", python_callable=update_manifests)

    [t_text, t_img, t_aud] >> t_shard >> t_manifest

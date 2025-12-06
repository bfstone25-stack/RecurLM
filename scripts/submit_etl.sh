
#!/usr/bin/env bash
set -euo pipefail
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi
echo "--- Submitting Titans++ ETL Job in [$TITANS_ENV] mode ---"
if [ "${TITANS_ENV:-LOCAL}" == "LOCAL" ]; then
    spark-submit --master "local[*]" --conf "spark.driver.memory=4g" app/etl/pipeline.py
else
    spark-submit         --master k8s://https://kubernetes.default.svc         --deploy-mode cluster         --conf spark.kubernetes.namespace=default         --conf spark.executor.instances=20         --conf spark.executor.memory=8g         --conf spark.executor.cores=4         app/etl/pipeline.py
fi

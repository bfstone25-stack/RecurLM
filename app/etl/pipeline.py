# app/etl/pipeline.py
from __future__ import annotations
import os
import json
from pyspark.sql import SparkSession
from app.config import settings

from app.etl.download import download_all_public_datasets
from app.etl.preprocess_text import preprocess_text_corpus
from app.etl.preprocess_images import preprocess_image_corpus
from app.etl.preprocess_audio import preprocess_audio_corpus
from app.etl.shard_writer import write_shards


def main() -> None:
    print("\n[ETL] ===== Titans++ ETL Pipeline Starting =====")

    output_root = settings.processed_data_path
    os.makedirs(output_root, exist_ok=True)

    # ----------------------------------------------------------
    # (1) Download public datasets (text + image + audio)
    # ----------------------------------------------------------
    paths = download_all_public_datasets(output_root)
    print(f"[ETL] Downloaded datasets:\n{json.dumps(paths, indent=2)}")

    # ----------------------------------------------------------
    # (2) Create Spark session (for large-scale data)
    # ----------------------------------------------------------
    spark = SparkSession.builder \
        .appName("Titans++_ETL") \
        .getOrCreate()

    # ----------------------------------------------------------
    # (3) TEXT pipeline
    # ----------------------------------------------------------
    text_df = preprocess_text_corpus(spark, paths["text"])
    print(f"[ETL] Text corpus: {text_df.count()} documents")

    # ----------------------------------------------------------
    # (4) IMAGE pipeline
    # ----------------------------------------------------------
    image_df = preprocess_image_corpus(spark, paths["images"])
    print(f"[ETL] Image corpus: {image_df.count()} records")

    # ----------------------------------------------------------
    # (5) AUDIO pipeline
    # ----------------------------------------------------------
    audio_df = preprocess_audio_corpus(spark, paths["audio"])
    print(f"[ETL] Audio corpus: {audio_df.count()} samples")

    # ----------------------------------------------------------
    # (6) Write unified shards
    # ----------------------------------------------------------
    shard_paths = write_shards(
        text_df=text_df,
        image_df=image_df,
        audio_df=audio_df,
        output_root=output_root,
        shard_size=10000
    )
    print(f"[ETL] Finished writing shards:\n{json.dumps(shard_paths, indent=2)}")

    spark.stop()
    print("[ETL] ===== Titans++ ETL Pipeline Complete =====\n")


if __name__ == "__main__":
    main()


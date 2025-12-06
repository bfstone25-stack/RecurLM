# app/etl/shard_writer.py

from __future__ import annotations
import os
from pyspark.sql import DataFrame
from typing import Dict


def write_shards(
    text_df: DataFrame,
    image_df: DataFrame,
    audio_df: DataFrame,
    output_root: str,
    shard_size: int = 10000
) -> Dict[str, str]:

    out_paths = {}

    text_path = os.path.join(output_root, "shards_text")
    img_path  = os.path.join(output_root, "shards_img")
    aud_path  = os.path.join(output_root, "shards_audio")

    text_df.write.mode("overwrite").parquet(text_path)
    image_df.write.mode("overwrite").parquet(img_path)
    audio_df.write.mode("overwrite").parquet(aud_path)

    out_paths["text"] = text_path
    out_paths["image"] = img_path
    out_paths["audio"] = aud_path

    return out_paths

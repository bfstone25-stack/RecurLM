# app/etl/preprocess_images.py

from __future__ import annotations
import os
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, udf
from pyspark.sql.types import BinaryType, StringType, IntegerType
from PIL import Image
import io
import base64
from typing import List


def _load_image(path: str) -> bytes:
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.resize((224, 224))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            return base64.b64encode(buf.getvalue())
    except Exception:
        return None


def preprocess_image_corpus(spark: SparkSession, paths: List[str]) -> DataFrame:
    """
    Loads images from extracted dataset directories (assumed unzipped externally).
    Output schema:
      ["image_bytes", "caption"]
    """
    # For demo: treat all files ending in .jpg as images
    image_files = []
    for p in paths:
        base_dir = os.path.dirname(p)
        for root, _, files in os.walk(base_dir):
            for f in files:
                if f.lower().endswith(".jpg") or f.lower().endswith(".jpeg"):
                    image_files.append(os.path.join(root, f))

    df = spark.createDataFrame(image_files, StringType()).toDF("path")

    @udf(BinaryType())
    def load_image_udf(path: str):
        return _load_image(path)

    df = df.withColumn("image_bytes", load_image_udf(col("path")))
    df = df.filter(col("image_bytes").isNotNull())

    # Dummy captions for now
    df = df.withColumn("caption", col("path"))

    return df

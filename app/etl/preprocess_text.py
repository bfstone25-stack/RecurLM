# app/etl/preprocess_text.py

from __future__ import annotations
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import udf, col
from pyspark.sql.types import ArrayType, IntegerType
from transformers import AutoTokenizer
from typing import List


def preprocess_text_corpus(spark: SparkSession, paths: List[str]) -> DataFrame:
    """
    Loads text from files, tokenizes it, and writes a clean Spark DataFrame:
        columns: ["text", "tokens"]
    """

    df = spark.read.text(paths).withColumnRenamed("value", "text")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    @udf(ArrayType(IntegerType()))
    def tokenize(text: str):
        return tokenizer.encode(text, truncation=True, max_length=4096)

    df = df.withColumn("tokens", tokenize(col("text")))
    df = df.filter(col("tokens").isNotNull())

    return df

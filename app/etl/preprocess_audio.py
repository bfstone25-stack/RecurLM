# app/etl/preprocess_audio.py

from __future__ import annotations
import os
import librosa
import numpy as np
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import udf, col
from pyspark.sql.types import BinaryType, StringType
import base64
from typing import List


def _audio_to_mels(path: str) -> bytes:
    try:
        y, sr = librosa.load(path, sr=16000)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
        S_db = librosa.power_to_db(S, ref=np.max)
        data = base64.b64encode(S_db.astype(np.float32).tobytes())
        return data
    except Exception:
        return None


def preprocess_audio_corpus(spark: SparkSession, paths: List[str]) -> DataFrame:
    audio_files = []
    for p in paths:
        base_dir = os.path.dirname(p)
        for root, _, files in os.walk(base_dir):
            for f in files:
                if f.lower().endswith(".flac") or f.lower().endswith(".wav"):
                    audio_files.append(os.path.join(root, f))

    df = spark.createDataFrame(audio_files, StringType()).toDF("path")

    @udf(BinaryType())
    def audio_to_mels_udf(path: str):
        return _audio_to_mels(path)

    df = df.withColumn("mel_bytes", audio_to_mels_udf(col("path")))
    df = df.filter(col("mel_bytes").isNotNull())

    return df

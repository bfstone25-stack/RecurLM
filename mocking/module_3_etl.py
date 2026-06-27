
"""
Module 3: Cross-Modal ETL Pipeline (Spark skeleton with safe fallbacks)

- Attempts to use PySpark where available.
- Falls back to a local, single-process flow if Spark is not installed.
- Uses CLIP only if transformers is installed; otherwise produces zeros to keep pipeline runnable.

This is intended as a *template* that can be promoted into a real ETL on a K8s/Spark stack.
"""

from __future__ import annotations

from typing import Iterator, Optional, List
import os

# Optional imports are guarded so the file can be imported without Spark/Transformers present.
try:
    from pyspark.sql import SparkSession, DataFrame
    from pyspark.sql.types import StructType, StructField, ArrayType, FloatType, StringType
    from pyspark.sql.functions import pandas_udf
    _HAVE_SPARK = True
except Exception:
    SparkSession = object  # type: ignore
    DataFrame = object     # type: ignore
    StructType = StructField = ArrayType = FloatType = StringType = object  # type: ignore
    pandas_udf = None
    _HAVE_SPARK = False

try:
    import pandas as pd
    import torch
    from transformers import CLIPProcessor, CLIPModel
    _HAVE_TX = True
except Exception:
    pd = None  # type: ignore
    torch = None  # type: ignore
    CLIPProcessor = CLIPModel = None  # type: ignore
    _HAVE_TX = False


FINAL_SCHEMA = None
if _HAVE_SPARK:
    FINAL_SCHEMA = StructType([
        StructField("text_chunk", StringType(), False),
        StructField("image_path", StringType(), True),
        StructField("pooled_text_embed", ArrayType(FloatType()), True),
        StructField("image_embed", ArrayType(FloatType()), True),
    ])


def get_spark_session(app_name: str = "Titans_Multimodal_Factory") -> Optional[SparkSession]:
    """Initialize Spark if available; return None otherwise."""
    if not _HAVE_SPARK:
        return None
    builder = SparkSession.builder.appName(app_name)
    # Example GPU reservation (cluster-specific tuning needed):
    builder = builder.config("spark.task.resource.gpu.amount", "1")
    return builder.getOrCreate()


def _calc_align_df_pandas(batch_df: "pd.DataFrame") -> "pd.DataFrame":
    """Helper for pandas_udf / local mode: compute aligned embeddings for a batch."""
    if not _HAVE_TX or pd is None:
        # produce zeros with the right structure
        out = pd.DataFrame({
            "text_chunk": batch_df["caption_text"],
            "image_path": batch_df.get("image_file_path", [""] * len(batch_df)),
            "pooled_text_embed": [[0.0] * 512 for _ in range(len(batch_df))],
            "image_embed": [[0.0] * 512 for _ in range(len(batch_df))],
        })
        return out

    model_name = "openai/clip-vit-base-patch32"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)

    texts: List[str] = batch_df["caption_text"].tolist()
    image_paths: List[str] = batch_df["image_file_path"].tolist()

    inputs = processor(text=texts, images=image_paths, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    text_embeds = outputs.text_embeds.detach().cpu().numpy().tolist()
    image_embeds = outputs.image_embeds.detach().cpu().numpy().tolist()

    return pd.DataFrame({
        "text_chunk": texts,
        "image_path": image_paths,
        "pooled_text_embed": text_embeds,
        "image_embed": image_embeds,
    })


if _HAVE_SPARK and pandas_udf is not None:
    # Define the pandas UDF only if Spark is present
    @pandas_udf(returnType=FINAL_SCHEMA)  # type: ignore[misc]
    def calculate_alignment_embeddings(iterator: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        for batch_df in iterator:
            yield _calc_align_df_pandas(batch_df)


def run_etl_job(source_multimodal_path: str, source_text_path: str, output_path: str) -> None:
    """
    ETL driver that tries Spark first; otherwise runs a local toy flow that writes a small Parquet/CSV.
    """
    if _HAVE_SPARK:
        # Spark path
        spark = get_spark_session()
        assert spark is not None
        raw_multimodal_df = spark.read.parquet(source_multimodal_path)
        aligned_df = raw_multimodal_df.mapInPandas(calculate_alignment_embeddings, schema=FINAL_SCHEMA)  # type: ignore[arg-type]

        # For text-only, we keep schema minimal for the demo
        raw_text_df = spark.read.text(source_text_path).withColumnRenamed("value", "text_chunk")
        unified_df = aligned_df.unionByName(raw_text_df, allowMissingColumns=True)

        # Save
        unified_df.write.mode("overwrite").parquet(output_path)
        print(f"[ETL] Spark pipeline wrote: {output_path}")
    else:
        # Local fallback path (no Spark). Reads a CSV and writes a CSV with embedded vectors.
        if pd is None:
            raise RuntimeError("Pandas is required for local ETL fallback.")
        if not os.path.exists(source_multimodal_path):
            raise FileNotFoundError(f"Local fallback expects CSV at {source_multimodal_path}")

        mm = pd.read_csv(source_multimodal_path)  # expects columns: caption_text,image_file_path
        out = _calc_align_df_pandas(mm)
        out.to_csv(output_path, index=False)
        print(f"[ETL] Local fallback wrote: {output_path}")

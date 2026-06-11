import os
from dataclasses import dataclass
from enum import Enum


class EnvType(Enum):
    LOCAL = "LOCAL"
    PRODUCTION = "PRODUCTION"


@dataclass
class AppSettings:
    # ── Environment ────────────────────────────────────────────────────────────
    env: EnvType = EnvType(os.getenv("TITANS_ENV", "LOCAL"))

    # ── Data paths ─────────────────────────────────────────────────────────────
    data_root: str = os.getenv("TITANS_DATA_ROOT", "/data/titans")

    @property
    def raw_data_path(self) -> str:
        return os.path.join(self.data_root, "raw")

    @property
    def processed_data_path(self) -> str:
        return os.path.join(self.data_root, "processed")

    @property
    def shards_path(self) -> str:
        return os.path.join(self.data_root, "shards")

    @property
    def manifests_path(self) -> str:
        return os.path.join(self.data_root, "manifests")

    # ── Ray ────────────────────────────────────────────────────────────────────
    ray_address: str = os.getenv("RAY_ADDRESS", "local")
    num_gpus: int = int(os.getenv("NUM_GPUS_PER_REPLICA", "0"))  # 0 = CPU-only; set to 1 on NVIDIA hosts

    # ── Redis cache ────────────────────────────────────────────────────────────
    redis_host: str = os.getenv("REDIS_HOST", "redis")
    redis_port: int = int(os.getenv("REDIS_PORT", "6379"))
    cache_ttl: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

    # ── MinIO / S3 ─────────────────────────────────────────────────────────────
    minio_endpoint: str = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
    minio_access_key: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    minio_secret_key: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    minio_bucket: str = os.getenv("MINIO_BUCKET", "titans-artifacts")

    # ── MLflow ─────────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
    mlflow_experiment: str = os.getenv("MLFLOW_EXPERIMENT", "titans-plus-plus")

    # ── Observability ──────────────────────────────────────────────────────────
    metrics_port: int = int(os.getenv("METRICS_PORT", "8001"))
    otlp_endpoint: str = os.getenv("OTLP_ENDPOINT", "http://jaeger:4317")

    # ── Security ───────────────────────────────────────────────────────────────
    api_keys: str = os.getenv("TITANS_API_KEYS", "")
    rate_limit_calls: int = int(os.getenv("RATE_LIMIT_CALLS", "20"))
    rate_limit_window: int = int(os.getenv("RATE_LIMIT_WINDOW_SECS", "60"))

    # ── Neo4j (dataset builder) ────────────────────────────────────────────────
    neo4j_uri: str = os.getenv("NEO4J_URI", "")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")

    # ── ChromaDB (dataset builder) ─────────────────────────────────────────────
    chroma_host: str = os.getenv("CHROMA_HOST", "chromadb")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))

    # ── Model ──────────────────────────────────────────────────────────────────
    d_model: int = int(os.getenv("TITANS_D_MODEL", "1024"))
    num_layers: int = int(os.getenv("TITANS_NUM_LAYERS", "6"))
    num_experts: int = int(os.getenv("TITANS_NUM_EXPERTS", "16"))
    top_r: int = int(os.getenv("TITANS_TOP_R", "2"))
    m_max: int = int(os.getenv("TITANS_M_MAX", "6"))

    @property
    def is_prod(self) -> bool:
        return self.env == EnvType.PRODUCTION


settings = AppSettings()

import os
from dataclasses import dataclass
from enum import Enum


class EnvType(Enum):
    LOCAL = "LOCAL"
    PRODUCTION = "PRODUCTION"


@dataclass
class AppSettings:
    # ---------------------------------------------------------
    # Environment
    # ---------------------------------------------------------
    env: EnvType = EnvType(os.getenv("TITANS_ENV", "LOCAL"))

    # ---------------------------------------------------------
    # Base project directory for ALL data
    # ---------------------------------------------------------
    data_root: str = os.getenv(
        "TITANS_DATA_ROOT",
        "/home/frankstone/Documents/Projects/ConvergeLM"
    )

    # Derived paths
    @property
    def raw_data_path(self) -> str:
        return os.path.join(self.data_root, "data/raw")

    @property
    def processed_data_path(self) -> str:
        return os.path.join(self.data_root, "data/processed")

    @property
    def shards_path(self) -> str:
        return os.path.join(self.data_root, "data/shards")

    @property
    def manifests_path(self) -> str:
        return os.path.join(self.data_root, "data/manifests")

    # ---------------------------------------------------------
    # Ray + GPU configuration
    # ---------------------------------------------------------
    ray_address: str = os.getenv("RAY_ADDRESS", "auto")
    num_gpus: int = int(os.getenv("NUM_GPUS_PER_REPLICA", "1"))

    # ---------------------------------------------------------
    # Neo4j
    # ---------------------------------------------------------
    neo4j_uri: str = os.getenv("NEO4J_URI", "")
    neo4j_user: str = os.getenv("NEO4J_USER", "")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")

    # ---------------------------------------------------------
    # ChromaDB
    # ---------------------------------------------------------
    chroma_host: str = os.getenv("CHROMA_HOST", "")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))

    # ---------------------------------------------------------
    # Optional external LLM service
    # ---------------------------------------------------------
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------
    @property
    def is_prod(self) -> bool:
        return self.env == EnvType.PRODUCTION


# Global singleton
settings = AppSettings()

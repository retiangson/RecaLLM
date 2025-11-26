from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    api_title: str = "Recall MAX – Local LLM Server"
    api_version: str = "1.0.0"

    api_key: str = "CHANGE_ME"

    # Base dirs (can be overridden)
    base_dir: Path = Path(__file__).resolve().parents[2]
    models_dir: Path = base_dir / "models"
    data_dir: Path = base_dir / "data"

    # LLM models (multiple subfolders under this root)
    llm_models_root: Path = models_dir / "llm"
    llm_default_model: str = "phi3"

    # Embeddings
    embedding_model_path: Path = models_dir / "embeddings"
    embedding_dim: int = 384  # all-MiniLM-L6-v2

    # Stable Diffusion
    sd_model_path: Path = models_dir / "sd15"

    # Whisper
    whisper_models_root: Path = models_dir / "whisper"
    whisper_default_model: str = "small.en"
    whisper_compute_type: str = "int8"

    # Runtime
    max_new_tokens: int = 512
    temperature: float = 0.7
    device: str = "auto"

    # FAISS / doc store
    faiss_index_path: Path = data_dir / "faiss.index"
    documents_path: Path = data_dir / "documents.jsonl"
    top_k_default: int = 5

    # Web search optional backend
    web_search_url: str | None = None
    web_search_api_key: str | None = None

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        env_prefix = "RECALL_"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    return settings

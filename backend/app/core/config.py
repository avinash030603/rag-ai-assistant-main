from pathlib import Path
from typing import List
from pydantic import ConfigDict
from pydantic_settings import BaseSettings

# Resolve backend root directory reliably regardless of working directory
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    PROJECT_NAME: str = "RAG AI Assistant"
    API_V1_STR: str = "/api"
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://localhost",
        "*",
    ]

    # Persistent storage paths
    STORAGE_DIR: Path = BACKEND_DIR / "storage"
    UPLOAD_DIR: Path = BACKEND_DIR / "storage" / "uploads"
    FAISS_INDEX_DIR: Path = BACKEND_DIR / "storage" / "faiss_index"
    DATA_DIR: Path = BACKEND_DIR / "app" / "data"
    DATABASE_URL: str = f"sqlite:///{(BACKEND_DIR / 'app' / 'data' / 'chat_history.db').as_posix()}"

    # Upload validation
    MAX_FILE_SIZE_MB: int = 20

    # Chunking defaults
    CHUNK_SIZE: int = 600
    CHUNK_OVERLAP: int = 120

    # Embedding & retrieval settings
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K: int = 4
    SIMILARITY_THRESHOLD: float = 0.25

    # LLM settings (CPU-friendly open-source FLAN-T5-base)
    LLM_MODEL_NAME: str = "google/flan-t5-base"
    LLM_MAX_INPUT_TOKENS: int = 480
    LLM_MAX_NEW_TOKENS: int = 200
    LLM_MIN_NEW_TOKENS: int = 8

    model_config = ConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        extra="ignore",
    )


settings = Settings()


def ensure_directories() -> None:
    """Ensure all required persistent storage directories exist."""
    settings.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    settings.FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)

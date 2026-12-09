from functools import lru_cache
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.utils.logger import logger


class EmbeddingService:
    """
    Wrapper around SentenceTransformer for generating normalized embeddings.
    Uses a single cached model instance for both document chunks and queries.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        try:
            logger.info(f"Loading embedding model: {model_name}")
            self.model = SentenceTransformer(model_name, device="cpu")
            self.dimension = int(self.model.get_sentence_embedding_dimension())
            logger.info(
                f"Embedding model loaded successfully (dimension={self.dimension})"
            )
        except Exception as exc:
            logger.error(f"Failed to load embedding model '{model_name}': {exc}")
            raise RuntimeError(
                f"Could not load embedding model '{model_name}'. "
                "If this is the first run, please ensure internet access is available "
                "to download the model from Hugging Face."
            ) from exc

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for a list of texts."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}"
            )
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized float32 embedding for a single query string."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query")
        return self.embed_texts([cleaned])


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return a cached singleton EmbeddingService instance."""
    return EmbeddingService(settings.EMBEDDING_MODEL_NAME)

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from app.core.config import settings, ensure_directories
from app.rag.embeddings import get_embedding_service
from app.utils.logger import logger

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


class FaissVectorStore:
    """
    Persistent FAISS vector store using IndexFlatIP (cosine similarity on L2-normalized
    vectors) and safe JSON metadata storage (no pickle deserialization).
    """

    def __init__(self, index_dir: Optional[Path] = None):
        ensure_directories()
        self.index_dir = Path(index_dir) if index_dir else settings.FAISS_INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / INDEX_FILENAME
        self.metadata_path = self.index_dir / METADATA_FILENAME
        self._lock = threading.RLock()

        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict[str, Any]] = []
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.dimension: Optional[int] = None
        self.embedding_model: str = settings.EMBEDDING_MODEL_NAME

        self._load_from_disk()

    def _reset_in_memory(self) -> None:
        self.index = None
        self.chunks = []
        self.documents = {}
        self.dimension = None

    def _load_from_disk(self) -> None:
        """Safely load existing FAISS index and JSON metadata from disk."""
        with self._lock:
            if not self.index_path.exists() and not self.metadata_path.exists():
                logger.info("No existing FAISS index found; starting with empty store")
                self._reset_in_memory()
                return

            if not self.index_path.exists() or not self.metadata_path.exists():
                logger.warning(
                    "Incomplete FAISS storage detected (index or metadata missing). "
                    "Resetting in-memory state; rebuild recommended."
                )
                self._reset_in_memory()
                return

            try:
                index = faiss.read_index(str(self.index_path))
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)

                chunks = meta.get("chunks", [])
                documents = meta.get("documents", {})
                dimension = meta.get("dimension")
                model_name = meta.get("embedding_model", settings.EMBEDDING_MODEL_NAME)

                if not isinstance(chunks, list) or not isinstance(documents, dict):
                    raise ValueError("Corrupted metadata structure")

                if index.ntotal != len(chunks):
                    raise ValueError(
                        f"Index/metadata mismatch: faiss ntotal={index.ntotal}, "
                        f"metadata chunks={len(chunks)}"
                    )

                if dimension is not None and index.d != int(dimension):
                    raise ValueError(
                        f"Dimension mismatch: index.d={index.d}, metadata={dimension}"
                    )

                if model_name != settings.EMBEDDING_MODEL_NAME:
                    logger.warning(
                        f"Index was built with '{model_name}', current setting is "
                        f"'{settings.EMBEDDING_MODEL_NAME}'. Consider rebuilding index."
                    )

                self.index = index
                self.chunks = chunks
                self.documents = documents
                self.dimension = index.d
                self.embedding_model = model_name
                logger.info(
                    f"Loaded FAISS index with {self.index.ntotal} vectors across "
                    f"{len(self.documents)} document(s)"
                )
            except Exception as exc:
                logger.error(f"Failed to load FAISS index from disk: {exc}")
                self._reset_in_memory()

    def _save_to_disk(self) -> None:
        """Atomically persist FAISS index and JSON metadata to disk."""
        with self._lock:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            if self.index is None or self.index.ntotal == 0:
                if self.index_path.exists():
                    self.index_path.unlink()
                if self.metadata_path.exists():
                    self.metadata_path.unlink()
                return

            if self.index.ntotal != len(self.chunks):
                raise RuntimeError(
                    f"Refusing to save out-of-sync index: {self.index.ntotal} vectors vs "
                    f"{len(self.chunks)} chunks"
                )

            # Write FAISS index to a temporary file first, then replace atomically
            fd_idx, tmp_idx = tempfile.mkstemp(dir=str(self.index_dir), suffix=".faiss.tmp")
            os.close(fd_idx)
            try:
                faiss.write_index(self.index, tmp_idx)
                os.replace(tmp_idx, self.index_path)
            except Exception:
                if os.path.exists(tmp_idx):
                    os.remove(tmp_idx)
                raise

            payload = {
                "embedding_model": self.embedding_model,
                "dimension": self.dimension,
                "total_vectors": self.index.ntotal,
                "documents": self.documents,
                "chunks": self.chunks,
            }
            fd_meta, tmp_meta = tempfile.mkstemp(dir=str(self.index_dir), suffix=".json.tmp")
            os.close(fd_meta)
            try:
                with open(tmp_meta, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                os.replace(tmp_meta, self.metadata_path)
            except Exception:
                if os.path.exists(tmp_meta):
                    os.remove(tmp_meta)
                raise

            logger.info(
                f"Persisted FAISS index ({self.index.ntotal} vectors) to {self.index_dir}"
            )

    def _ensure_index(self, dimension: int) -> None:
        if self.index is None:
            self.index = faiss.IndexFlatIP(dimension)
            self.dimension = dimension
        elif self.index.d != dimension:
            raise ValueError(
                f"Existing FAISS index dimension ({self.index.d}) does not match "
                f"embedding dimension ({dimension}). Please rebuild the index."
            )

    def add_document_chunks(
        self,
        filename: str,
        file_hash: str,
        num_pages: int,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Add a document's chunks to the FAISS index.
        Handles duplicates by file hash and replaces stale chunks if a filename is re-uploaded.
        """
        if not chunks:
            raise ValueError("No text chunks provided for indexing.")

        embedder = get_embedding_service()

        with self._lock:
            existing_doc = self.documents.get(filename)
            if existing_doc and existing_doc.get("file_hash") == file_hash:
                logger.info(f"Duplicate upload detected for '{filename}' (same content)")
                return {
                    "filename": filename,
                    "chunks_added": 0,
                    "total_chunks": existing_doc.get("num_chunks", len(chunks)),
                    "duplicate": True,
                }

            # Check if identical content exists under a different filename
            for doc_name, meta in self.documents.items():
                if meta.get("file_hash") == file_hash and doc_name != filename:
                    logger.info(
                        f"File '{filename}' matches already-indexed '{doc_name}' by hash"
                    )
                    return {
                        "filename": filename,
                        "chunks_added": 0,
                        "total_chunks": meta.get("num_chunks", len(chunks)),
                        "duplicate": True,
                        "duplicate_of": doc_name,
                    }

            # If same filename was uploaded with modified content, remove old chunks first
            if existing_doc:
                logger.info(f"Replacing existing indexed chunks for '{filename}'")
                self._remove_document_from_memory(filename)

            texts = [c["text"] for c in chunks]
            vectors = embedder.embed_texts(texts)

            self._ensure_index(vectors.shape[1])
            self.embedding_model = embedder.model_name
            self.index.add(vectors)

            for chunk in chunks:
                self.chunks.append(
                    {
                        "source": filename,
                        "page": chunk.get("page", 1),
                        "chunk_id": chunk.get("chunk_id", 0),
                        "text": chunk["text"],
                    }
                )

            self.documents[filename] = {
                "filename": filename,
                "file_hash": file_hash,
                "num_pages": num_pages,
                "num_chunks": len(chunks),
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }

            self._save_to_disk()

            return {
                "filename": filename,
                "chunks_added": len(chunks),
                "total_chunks": len(chunks),
                "duplicate": False,
            }

    def _remove_document_from_memory(self, filename: str) -> bool:
        """Remove a document's chunks and rebuild the in-memory FAISS index from remaining chunks."""
        if filename not in self.documents and not any(
            c.get("source") == filename for c in self.chunks
        ):
            return False

        remaining_chunks = [c for c in self.chunks if c.get("source") != filename]
        self.documents.pop(filename, None)

        if not remaining_chunks:
            self._reset_in_memory()
            return True

        embedder = get_embedding_service()
        vectors = embedder.embed_texts([c["text"] for c in remaining_chunks])
        new_index = faiss.IndexFlatIP(vectors.shape[1])
        new_index.add(vectors)

        self.index = new_index
        self.chunks = remaining_chunks
        self.dimension = vectors.shape[1]
        self.embedding_model = embedder.model_name
        return True

    def delete_document(self, filename: str) -> bool:
        """Remove a document from the FAISS index and persist updated state."""
        with self._lock:
            removed = self._remove_document_from_memory(filename)
            if removed:
                self._save_to_disk()
            return removed

    def rebuild_from_chunks(
        self,
        documents_meta: Dict[str, Dict[str, Any]],
        all_chunks: List[Dict[str, Any]],
    ) -> int:
        """Rebuild the entire FAISS index from scratch given document metadata and chunks."""
        with self._lock:
            if not all_chunks:
                self._reset_in_memory()
                self._save_to_disk()
                return 0

            embedder = get_embedding_service()
            vectors = embedder.embed_texts([c["text"] for c in all_chunks])
            new_index = faiss.IndexFlatIP(vectors.shape[1])
            new_index.add(vectors)

            self.index = new_index
            self.chunks = all_chunks
            self.documents = documents_meta
            self.dimension = vectors.shape[1]
            self.embedding_model = embedder.model_name
            self._save_to_disk()
            return self.index.ntotal

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic similarity search against the FAISS index.
        Returns matched chunks sorted by cosine similarity descending.
        """
        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return []

            k = min(top_k or settings.TOP_K, self.index.ntotal)
            threshold = (
                settings.SIMILARITY_THRESHOLD if min_score is None else min_score
            )

            embedder = get_embedding_service()
            query_vec = embedder.embed_query(query)
            if query_vec.shape[1] != self.index.d:
                raise ValueError(
                    f"Query embedding dimension ({query_vec.shape[1]}) does not match "
                    f"index dimension ({self.index.d})."
                )

            scores, indices = self.index.search(query_vec, k)
            results: List[Dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                sim_score = float(score)
                if sim_score < threshold:
                    continue
                chunk = self.chunks[idx]
                results.append(
                    {
                        "source": chunk["source"],
                        "page": chunk.get("page", 1),
                        "chunk_id": chunk.get("chunk_id", idx),
                        "text": chunk["text"],
                        "score": round(sim_score, 4),
                    }
                )
            return results

    def is_empty(self) -> bool:
        with self._lock:
            return self.index is None or self.index.ntotal == 0

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "index_exists": self.index_path.exists() and self.metadata_path.exists(),
                "total_vectors": int(self.index.ntotal) if self.index is not None else 0,
                "total_documents": len(self.documents),
                "embedding_model": self.embedding_model,
                "dimension": self.dimension,
                "index_dir": str(self.index_dir),
                "documents": list(self.documents.values()),
            }


_vector_store_instance: Optional[FaissVectorStore] = None
_store_lock = threading.Lock()


def get_vector_store() -> FaissVectorStore:
    """Return a singleton FaissVectorStore instance."""
    global _vector_store_instance
    with _store_lock:
        if _vector_store_instance is None:
            _vector_store_instance = FaissVectorStore()
        return _vector_store_instance

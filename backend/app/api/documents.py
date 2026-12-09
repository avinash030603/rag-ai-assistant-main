from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from app.core.config import ensure_directories, settings
from app.models.schema import (
    DeleteDocumentResponse,
    RebuildIndexResponse,
    VectorStatusResponse,
)
from app.rag.chunker import chunk_pages
from app.rag.loader import compute_file_hash, load_pdf
from app.rag.vector_store import get_vector_store
from app.utils.logger import logger

router = APIRouter()


@router.get("/documents", response_model=VectorStatusResponse)
@router.get("/vector-status", response_model=VectorStatusResponse)
def list_documents_and_status():
    """Return uploaded document metadata and FAISS index status."""
    status = get_vector_store().get_status()
    return VectorStatusResponse(**status)


@router.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(filename: str):
    """Delete a stored PDF and remove its vectors from FAISS."""
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    store = get_vector_store()
    removed_from_index = store.delete_document(safe_name)

    file_path = settings.UPLOAD_DIR / safe_name
    removed_file = False
    if file_path.exists():
        file_path.unlink()
        removed_file = True

    if not removed_from_index and not removed_file:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    return DeleteDocumentResponse(
        filename=safe_name,
        deleted=True,
        message=f"Deleted '{safe_name}' and updated FAISS index.",
    )


@router.post("/documents/rebuild", response_model=RebuildIndexResponse)
def rebuild_faiss_index():
    """Rebuild the entire FAISS index from all PDFs stored in backend/storage/uploads."""
    ensure_directories()
    pdf_files = sorted(settings.UPLOAD_DIR.glob("*.pdf"))

    documents_meta: Dict[str, Dict[str, Any]] = {}
    all_chunks: List[Dict[str, Any]] = []

    for pdf_path in pdf_files:
        try:
            extracted = load_pdf(pdf_path)
            chunks = chunk_pages(extracted["pages"], source=pdf_path.name)
            if not chunks:
                continue
            file_hash = compute_file_hash(pdf_path)
            documents_meta[pdf_path.name] = {
                "filename": pdf_path.name,
                "file_hash": file_hash,
                "num_pages": extracted["num_pages"],
                "num_chunks": len(chunks),
                "uploaded_at": "",
            }
            all_chunks.extend(chunks)
        except Exception as exc:
            logger.warning(f"Skipping '{pdf_path.name}' during rebuild: {exc}")

    try:
        total_vectors = get_vector_store().rebuild_from_chunks(documents_meta, all_chunks)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return RebuildIndexResponse(
        total_documents=len(documents_meta),
        total_vectors=total_vectors,
        status=f"Rebuilt FAISS index with {total_vectors} vectors from {len(documents_meta)} document(s).",
    )

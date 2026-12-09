from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import ensure_directories, settings
from app.models.schema import UploadResponse
from app.rag.chunker import chunk_pages
from app.rag.loader import compute_file_hash, load_pdf
from app.rag.vector_store import get_vector_store
from app.utils.logger import logger

router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    ensure_directories()

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    safe_filename = Path(file.filename).name
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are allowed.")

    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    content = await file.read()
    await file.close()

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.MAX_FILE_SIZE_MB} MB.",
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file. File content does not have a valid PDF header.",
        )

    file_path = settings.UPLOAD_DIR / safe_filename
    try:
        with open(file_path, "wb") as f:
            f.write(content)
        logger.info(f"Saved uploaded PDF to {file_path}")

        extracted = load_pdf(file_path)
        chunks = chunk_pages(
            pages=extracted["pages"],
            source=safe_filename,
        )
        if not chunks:
            raise ValueError("No meaningful text chunks could be created from this PDF.")

        file_hash = compute_file_hash(file_path)
        result = get_vector_store().add_document_chunks(
            filename=safe_filename,
            file_hash=file_hash,
            num_pages=extracted["num_pages"],
            chunks=chunks,
        )

        if result.get("duplicate"):
            dup_of = result.get("duplicate_of")
            msg = (
                f"Duplicate content detected (matches '{dup_of}'); already indexed ({result['total_chunks']} chunks)"
                if dup_of
                else f"Document already indexed ({result['total_chunks']} chunks)"
            )
            return UploadResponse(
                filename=safe_filename,
                status=msg,
                num_pages=extracted["num_pages"],
                num_chunks=result["total_chunks"],
                duplicate=True,
            )

        return UploadResponse(
            filename=safe_filename,
            status=f"Uploaded, chunked & indexed ({result['chunks_added']} chunks)",
            num_pages=extracted["num_pages"],
            num_chunks=result["chunks_added"],
            duplicate=False,
        )

    except ValueError as exc:
        if file_path.exists():
            file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error(f"Runtime error while indexing '{safe_filename}': {exc}")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Unexpected error uploading '{safe_filename}': {exc}")
        raise HTTPException(
            status_code=500, detail="Failed to process and index PDF document."
        ) from exc

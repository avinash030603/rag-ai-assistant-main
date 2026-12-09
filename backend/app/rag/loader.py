import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.utils.logger import logger


def compute_file_hash(file_path: str | Path) -> str:
    """Compute SHA-256 hash of a file for duplicate detection."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and strip null bytes from extracted PDF text."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(file_path: str | Path) -> Dict[str, Any]:
    """
    Extract and clean text page-by-page from a PDF file using PyPDF.
    Validates against corrupt, encrypted, empty, and scanned (image-only) PDFs.
    """
    path = Path(file_path)
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError("Uploaded PDF file is empty.")

    with open(path, "rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        raise ValueError("Invalid PDF file format (missing PDF header).")

    logger.info(f"Loading PDF from {path}")
    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ValueError(f"Could not read PDF file (corrupted or invalid): {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to open PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise ValueError("Encrypted PDF files are not supported.")
        except Exception as exc:
            raise ValueError("Encrypted PDF files are not supported.") from exc

    num_pages = len(reader.pages)
    if num_pages == 0:
        raise ValueError("The uploaded PDF has 0 pages.")

    pages: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning(f"Failed to extract text from page {idx} of {path.name}: {exc}")
            raw_text = ""

        cleaned = clean_extracted_text(raw_text)
        if cleaned:
            pages.append({"page": idx, "text": cleaned})

    if not pages:
        raise ValueError(
            "No extractable text found in the PDF. It appears to be empty or a scanned image PDF."
        )

    logger.info(
        f"Extracted text from {len(pages)}/{num_pages} non-empty page(s) in {path.name}"
    )
    return {"pages": pages, "num_pages": num_pages}

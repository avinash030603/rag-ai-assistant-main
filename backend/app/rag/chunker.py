from typing import Any, Dict, List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.utils.logger import logger


def chunk_pages(
    pages: List[Dict[str, Any]],
    source: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Split extracted PDF pages into overlapping chunks while preserving
    source filename, page number, and sequential chunk IDs.
    """
    effective_size = chunk_size or settings.CHUNK_SIZE
    effective_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    if effective_overlap >= effective_size:
        effective_overlap = max(0, effective_size // 4)

    logger.info(
        f"Chunking '{source}' (chunk_size={effective_size}, chunk_overlap={effective_overlap})"
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=effective_size,
        chunk_overlap=effective_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict[str, Any]] = []
    chunk_counter = 0

    for page_item in pages:
        page_num = page_item["page"]
        page_text = page_item["text"]
        if not page_text.strip():
            continue

        split_texts = splitter.split_text(page_text)
        for piece in split_texts:
            cleaned_piece = piece.strip()
            if not cleaned_piece:
                continue
            chunks.append(
                {
                    "source": source,
                    "page": page_num,
                    "chunk_id": chunk_counter,
                    "text": cleaned_piece,
                }
            )
            chunk_counter += 1

    logger.info(f"Created {len(chunks)} chunk(s) from '{source}'")
    return chunks

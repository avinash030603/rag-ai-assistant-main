from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")


class SourceCitation(BaseModel):
    filename: str
    page: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceCitation] = []
    grounded: bool = True


class UploadResponse(BaseModel):
    filename: str
    status: str
    num_pages: int = 0
    num_chunks: int = 0
    duplicate: bool = False


class ChatHistoryItem(BaseModel):
    id: int
    question: str
    answer: str
    source: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentInfo(BaseModel):
    filename: str
    file_hash: str
    num_pages: int
    num_chunks: int
    uploaded_at: str


class VectorStatusResponse(BaseModel):
    index_exists: bool
    total_vectors: int
    total_documents: int
    embedding_model: str
    dimension: Optional[int] = None
    index_dir: str
    documents: List[DocumentInfo] = []


class DeleteDocumentResponse(BaseModel):
    filename: str
    deleted: bool
    message: str


class RebuildIndexResponse(BaseModel):
    total_documents: int
    total_vectors: int
    status: str

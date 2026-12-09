from fastapi import APIRouter
from app.rag.vector_store import get_vector_store

router = APIRouter()


@router.get("/health")
def health():
    store = get_vector_store()
    status = store.get_status()
    return {
        "status": "healthy",
        "total_documents": status["total_documents"],
        "total_vectors": status["total_vectors"],
    }

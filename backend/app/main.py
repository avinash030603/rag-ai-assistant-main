from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, documents, health, history, upload
from app.core.config import ensure_directories, settings
from app.db.database import init_db
from app.rag.vector_store import get_vector_store
from app.utils.logger import logger


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_directories()
    init_db()
    store = get_vector_store()
    logger.info(
        f"Startup complete. FAISS vectors={store.get_status()['total_vectors']}, "
        f"documents={store.get_status()['total_documents']}"
    )
    yield


app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix=settings.API_V1_STR, tags=["health"])
app.include_router(upload.router, prefix=settings.API_V1_STR, tags=["upload"])
app.include_router(chat.router, prefix=settings.API_V1_STR, tags=["chat"])
app.include_router(history.router, prefix=settings.API_V1_STR, tags=["history"])
app.include_router(documents.router, prefix=settings.API_V1_STR, tags=["documents"])

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import ChatHistory
from app.models.schema import ChatRequest, ChatResponse
from app.rag.qa_chain import NO_DOCS_MSG, answer_question
from app.rag.vector_store import get_vector_store
from app.utils.logger import logger

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    vector_store = get_vector_store()
    if vector_store.is_empty():
        return ChatResponse(
            answer=NO_DOCS_MSG,
            sources=[],
            grounded=False,
        )

    try:
        result = answer_question(question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error(f"Model error during chat: {exc}")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Chat processing failed: {exc}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while generating the answer.",
        ) from exc

    sources = result.get("sources", [])
    source_summary = (
        ", ".join(f"{s['filename']} (p.{s['page']})" for s in sources)
        if sources
        else None
    )

    chat_entry = ChatHistory(
        question=question,
        answer=result["answer"],
        source=source_summary,
    )
    db.add(chat_entry)
    db.commit()
    logger.info(f"Saved chat entry id={chat_entry.id} to SQLite")

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        grounded=result.get("grounded", True),
    )

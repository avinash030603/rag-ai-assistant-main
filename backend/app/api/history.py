from typing import List
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import ChatHistory
from app.models.schema import ChatHistoryItem

router = APIRouter()


@router.get("/history", response_model=List[ChatHistoryItem])
def get_chat_history(
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    chats = (
        db.query(ChatHistory)
        .order_by(ChatHistory.created_at.desc(), ChatHistory.id.desc())
        .limit(limit)
        .all()
    )
    return chats

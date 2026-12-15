import sys
from pathlib import Path
from typing import List, Optional

# Добавляем корень проекта в путь для корректных импортов
sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from src.config import TOP_K_CHUNKS
from src.database import QueryFeedback, QueryLog, SessionLocal
from src.rag_engine import answer_with_rag

app = FastAPI(
    title="Bank FAQ Assistant API",
    description="REST API для вопросно-ответной системы по банковским продуктам на базе RAG и Qwen2.5",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="Вопрос клиента")
    top_k: int = Field(default=TOP_K_CHUNKS, ge=1, le=10)


class SourceItem(BaseModel):
    doc_name: str
    category: str
    chunk_id: int
    distance: float
    similarity: float
    chunk_text: str


class QueryResponse(BaseModel):
    log_id: int
    query: str
    answer: str
    sources: List[SourceItem]
    confidence: float
    latency_ms: int


class FeedbackRequest(BaseModel):
    log_id: int
    is_positive: bool
    comment: Optional[str] = None


@app.get("/health", tags=["System"])
def health_check():
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        return {
            "status": "healthy",
            "database": "connected",
            "vector_search": "active",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка соединения с БД: {exc}")
    finally:
        db.close()


@app.post("/api/v1/chat", response_model=QueryResponse, tags=["Chat"])
def chat_endpoint(request: QueryRequest):
    question = request.question.strip()
    if len(question) < 3:
        raise HTTPException(status_code=400, detail="Вопрос должен содержать не менее 3 символов.")

    try:
        result = answer_with_rag(question, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка RAG-пайплайна: {exc}")

    sources_str = ", ".join({s["doc_name"] for s in result["sources"]})

    db = SessionLocal()
    try:
        log_entry = QueryLog(
            user_query=question,
            response_text=result["answer"],
            sources_used=sources_str,
            latency_ms=result["latency_ms"],
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)
        log_id = log_entry.id
    finally:
        db.close()

    return QueryResponse(
        log_id=log_id,
        query=result["query"],
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
        confidence=result["confidence"],
        latency_ms=result["latency_ms"],
    )


@app.post("/api/v1/feedback", tags=["Feedback"])
def submit_feedback(feedback: FeedbackRequest):
    db = SessionLocal()
    try:
        log_exists = db.query(QueryLog).filter(QueryLog.id == feedback.log_id).first()
        if not log_exists:
            raise HTTPException(status_code=404, detail="Запись лога не найдена.")

        fb = QueryFeedback(
            log_id=feedback.log_id,
            is_positive=feedback.is_positive,
            comment=feedback.comment,
        )
        db.add(fb)
        db.commit()
        return {"status": "saved", "log_id": feedback.log_id}
    finally:
        db.close()
import os
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Text, 
    DateTime, Boolean, ForeignKey, JSON
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

from src.config import DATABASE_URL

engine = create_engine(
    DATABASE_URL,
    client_encoding="utf8",
    connect_args={"options": "-c client_encoding=utf8"}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Document(Base):
    """Таблица 1: Справочник загруженных документов банка"""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    category = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    """Таблица 2: Текстовые чанки с векторными эмбеддингами"""
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(JSON, nullable=False)  # Вектор 768 чисел хранится в JSON
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")


class QueryLog(Base):
    """Таблица 3: Логирование запросов клиентов"""
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    user_query = Column(Text, nullable=False)
    response_text = Column(Text, nullable=False)
    sources_used = Column(Text)
    latency_ms = Column(Integer, nullable=False)

    feedback = relationship("QueryFeedback", back_populates="log", uselist=False)


class QueryFeedback(Base):
    """Таблица 4: Пользовательские оценки (Like/Dislike)"""
    __tablename__ = "query_feedbacks"

    id = Column(Integer, primary_key=True, index=True)
    log_id = Column(Integer, ForeignKey("query_logs.id", ondelete="CASCADE"), nullable=False)
    is_positive = Column(Boolean, nullable=False)
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    log = relationship("QueryLog", back_populates="feedback")


def init_db():
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    print("Запуск автоматического скрипта создания схемы БД...")
    try:
        init_db()
        print("\n УСПЕХ: Структура базы данных полностью создана в PostgreSQL!")
        print("  - Таблица 'documents' создана")
        print("  - Таблица 'document_chunks' с эмбеддингами создана")
        print("  - Таблица 'query_logs' для мониторинга создана")
        print("  - Таблица 'query_feedbacks' для оценки создана")
    except Exception as e:
        print("\n Ошибка при выполнении скрипта миграции:")
        print(e)
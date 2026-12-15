import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

# Гарантируем видимость пакетов из корня проекта
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import EMBEDDING_MODEL_NAME, MIN_SIMILARITY_THRESHOLD, TOP_K_CHUNKS
from src.database import Document, DocumentChunk, SessionLocal

# Легковесная модель Qwen 2.5 (работает на любом слабом ПК без видеокарты, вес всего ~900 МБ)
LOCAL_QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

RAG_SYSTEM_PROMPT = """Ты — официальный ИИ-консультант банка по продуктам для физических лиц.
Отвечай на вопрос клиента СТРОГО на основании приведённых фрагментов базы знаний.

Правила:
1. Запрещено придумывать цифры, ставки, комиссии, сроки и условия, которых нет в контексте.
2. Если в предоставленных документах нет точного ответа на вопрос, честно скажи: "В базе знаний банка отсутствует информация для точного ответа на этот вопрос."
3. В конце ответа кратко укажи источник (название документа).
4. Отвечай на русском языке кратко и точно."""

BASELINE_SYSTEM_PROMPT = """Ты — консультант банка по продуктам для физических лиц.
Ответь на вопрос клиента на русском языке кратко и по существу."""


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def get_qwen_pipeline():
    print(f"Инициализация локальной модели {LOCAL_QWEN_MODEL} (CPU mode)...")
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_QWEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        LOCAL_QWEN_MODEL,
        torch_dtype=torch.float32,
        device_map="cpu",
    )
    return tokenizer, model


def _call_qwen(system_prompt: str, user_prompt: str, max_new_tokens: int = 150) -> str:
    tokenizer, model = get_qwen_pipeline()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt")

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Отрезаем токены запроса от сгенерированного ответа
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def retrieve_chunks(question: str, top_k: int = TOP_K_CHUNKS) -> List[Dict]:
    embedder = get_embedder()
    query_vec = np.array(embedder.encode(question, normalize_embeddings=True), dtype=np.float32)

    db = SessionLocal()
    try:
        rows = (
            db.query(
                DocumentChunk.id,
                DocumentChunk.chunk_index,
                DocumentChunk.chunk_text,
                DocumentChunk.embedding,
                Document.title,
                Document.category,
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .all()
        )

        if not rows:
            return []

        scored = []
        for row in rows:
            chunk_vec = np.array(row.embedding, dtype=np.float32)
            sim = float(np.dot(query_vec, chunk_vec))
            scored.append(
                {
                    "chunk_id": row.id,
                    "chunk_index": row.chunk_index,
                    "doc_name": row.title,
                    "category": row.category,
                    "chunk_text": row.chunk_text,
                    "distance": round(float(1.0 - sim), 4),
                    "similarity": round(sim, 4),
                }
            )

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]
    finally:
        db.close()


def answer_with_baseline(question: str) -> Dict:
    """Baseline: чистый Qwen без контекста RAG (требование методички)."""
    start = time.perf_counter()
    answer = _call_qwen(BASELINE_SYSTEM_PROMPT, question)
    latency_ms = int((time.perf_counter() - start) * 1000)
    return {
        "query": question,
        "answer": answer,
        "sources": [],
        "confidence": 0.0,
        "latency_ms": latency_ms,
    }


def answer_with_rag(question: str, top_k: int = TOP_K_CHUNKS) -> Dict:
    """RAG: векторный поиск по PostgreSQL + генерация через Qwen."""
    start = time.perf_counter()
    chunks = retrieve_chunks(question, top_k=top_k)

    if not chunks or chunks[0]["similarity"] < MIN_SIMILARITY_THRESHOLD:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return {
            "query": question,
            "answer": (
                "В базе знаний банка не найдено достаточно релевантной информации. "
                "Обратитесь в контакт-центр по номеру 147."
            ),
            "sources": chunks,
            "confidence": chunks[0]["similarity"] if chunks else 0.0,
            "latency_ms": latency_ms,
        }

    context_str = "\n".join([f"[{c['doc_name']}]: {c['chunk_text']}" for c in chunks])
    user_prompt = f"Контекст из регламентов банка:\n{context_str}\n\nВопрос клиента: {question}\nОтвет:"

    answer = _call_qwen(RAG_SYSTEM_PROMPT, user_prompt)
    latency_ms = int((time.perf_counter() - start) * 1000)

    return {
        "query": question,
        "answer": answer,
        "sources": chunks,
        "confidence": chunks[0]["similarity"],
        "latency_ms": latency_ms,
    }
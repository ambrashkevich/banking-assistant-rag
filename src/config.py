import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/bank_rag"
)

# Параметры эмбеддингов и чанкинга
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
)
EMBEDDING_DIM = 768
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K_CHUNKS = int(os.getenv("TOP_K_CHUNKS", 3))
MIN_SIMILARITY_THRESHOLD = float(os.getenv("MIN_SIMILARITY_THRESHOLD", 0.35))

# Настройки LLM (по умолчанию локальный Ollama с Qwen2.5-1.5B-Instruct)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen2.5:1.5b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))

# Опционально: отдельная модель-судья для оценки метрик (например, Groq / OpenRouter / та же Ollama)
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL", LLM_BASE_URL)
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY", LLM_API_KEY)
JUDGE_MODEL_NAME = os.getenv("JUDGE_MODEL_NAME", LLM_MODEL_NAME)
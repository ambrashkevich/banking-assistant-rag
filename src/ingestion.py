import argparse
from pathlib import Path
from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL_NAME
from src.database import Document, DocumentChunk, SessionLocal, init_db


def infer_category(filename: str) -> str:
    name = filename.lower()
    if any(k in name for k in ["deposit", "вклад", "накопитель", "пенсион"]):
        return "deposits"
    if any(k in name for k in ["card", "карт", "кэшбэк", "перевод"]):
        return "cards"
    if any(k in name for k in ["loan", "credit", "кредит", "ипотек", "авто", "рефинанс"]):
        return "loans"
    return "general"


def read_document_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8").strip()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    raise ValueError(f"Неподдерживаемый формат файла: {file_path.name}")


def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def ingest_directory(raw_dir: Path, reset: bool = False) -> Tuple[int, int]:
    init_db()
    files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}
    )
    if not files:
        raise FileNotFoundError(f"В директории {raw_dir} нет документов (.txt/.md/.pdf)")

    print(f"Загрузка модели эмбеддингов: {EMBEDDING_MODEL_NAME}...")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    db = SessionLocal()
    docs_added = 0
    chunks_added = 0

    try:
        if reset:
            db.query(DocumentChunk).delete()
            db.query(Document).delete()
            db.commit()
            print("Старые документы и чанки удалены.")

        existing_titles = {row[0] for row in db.query(Document.title).all()}

        for file_path in files:
            if file_path.name in existing_titles:
                print(f"[Пропуск] Документ уже в БД: {file_path.name}")
                continue

            text = read_document_text(file_path)
            if not text:
                print(f"[Пропуск] Пустой файл: {file_path.name}")
                continue

            chunks = split_text_into_chunks(text)
            embeddings = embedder.encode(
                chunks,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            doc = Document(
                title=file_path.name,
                category=infer_category(file_path.name),
            )
            db.add(doc)
            db.flush()  # получаем doc.id до коммита

            for idx, (chunk_text, emb) in enumerate(zip(chunks, embeddings)):
                db.add(
                    DocumentChunk(
                        document_id=doc.id,
                        chunk_index=idx,
                        chunk_text=chunk_text,
                        embedding=emb.tolist(),
                    )
                )

            db.commit()
            docs_added += 1
            chunks_added += len(chunks)
            print(f"[OK] {file_path.name}: {len(chunks)} чанков")

        return docs_added, chunks_added
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Индексация базы знаний банка в pgvector")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--reset", action="store_true", help="Очистить БД перед индексацией")
    args = parser.parse_args()

    docs, chunks = ingest_directory(args.raw_dir, reset=args.reset)
    print(f"\nГотово! Загружено документов: {docs}, чанков: {chunks}")
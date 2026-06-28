from pathlib import Path

from langchain_community.vectorstores import FAISS
from embeddings import HashingEmbeddings


PROJECT_DIR = Path(__file__).resolve().parent


def split_text(text, chunk_size=500, chunk_overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - chunk_overlap

    return chunks


def create_vector_store(text):
    chunks = split_text(text)
    embeddings = HashingEmbeddings()
    vector_store = FAISS.from_texts(chunks, embeddings)

    vector_store.save_local(PROJECT_DIR / "vector_store")

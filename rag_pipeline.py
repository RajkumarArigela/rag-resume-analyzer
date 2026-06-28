import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from embeddings import HashingEmbeddings


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")


def get_rag_response(query):
    if not (PROJECT_DIR / "vector_store").exists():
        raise FileNotFoundError("vector_store")

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GOOGLE_API_KEY. Add it to a .env file first.")

    embeddings = HashingEmbeddings()
    db = FAISS.load_local(
        PROJECT_DIR / "vector_store",
        embeddings,
        allow_dangerous_deserialization=True,
    )

    docs = db.similarity_search(query, k=3)
    context = "\n\n".join(doc.page_content for doc in docs)

    llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0.3,
    api_key=api_key,
)
    prompt = f"""
Use the context below to answer the question. If the answer is not present in
the context, say that you do not know.

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)
    return response.content

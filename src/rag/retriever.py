"""
Retriever: loads the persisted ChromaDB store (built by ingest.py) and
exposes a simple retrieve() function used by generator.py.
The store is loaded lazily and cached for the lifetime of the process.
"""
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

ROOT = Path(__file__).parents[2]
VECTOR_DB_DIR = ROOT / "data" / "vector_db"
COLLECTION_NAME = "skin_medical_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_store: Chroma | None = None


def _get_store() -> Chroma:
    global _store
    if _store is None:
        if not VECTOR_DB_DIR.exists():
            raise RuntimeError(
                "Vector store not found. Run `python -m src.rag.ingest` first."
            )
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        _store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(VECTOR_DB_DIR),
        )
    return _store


def retrieve(query: str, k: int = 5) -> list[str]:
    """Return the top-k most relevant text chunks for a given query string."""
    docs = _get_store().similarity_search(query, k=k)
    return [doc.page_content for doc in docs]

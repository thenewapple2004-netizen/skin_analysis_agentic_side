"""
Ingestion pipeline: loads all PDFs from data/raw_books/, splits them into chunks,
embeds each chunk, and persists the result in a local ChromaDB vector store.

Run this script once (and again whenever you add new books):
    python -m src.rag.ingest
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

ROOT = Path(__file__).parents[2]
RAW_BOOKS_DIR = ROOT / "data" / "raw_books"
VECTOR_DB_DIR = ROOT / "data" / "vector_db"
COLLECTION_NAME = "skin_medical_docs"

# Local, offline embedding model — no API key required.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def load_documents():
    pdf_files = [p for p in RAW_BOOKS_DIR.glob("*.pdf")]
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {RAW_BOOKS_DIR}. Drop your medical books there and re-run."
        )
    docs = []
    for path in pdf_files:
        print(f"  Loading: {path.name}")
        loader = PyPDFLoader(str(path))
        docs.extend(loader.load())
    print(f"  -> {len(docs)} pages from {len(pdf_files)} file(s).")
    return docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"  -> {len(chunks)} chunks after splitting.")
    return chunks


def build_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DB_DIR),
    )
    print(f"  -> Vector store saved to {VECTOR_DB_DIR}")
    return store


def run():
    print("[1/3] Loading documents...")
    docs = load_documents()

    print("[2/3] Chunking documents...")
    chunks = chunk_documents(docs)

    print("[3/3] Building / updating vector store...")
    build_vector_store(chunks)

    print("Ingestion complete.")


if __name__ == "__main__":
    run()

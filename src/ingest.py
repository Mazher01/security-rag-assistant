"""Ingest security-framework PDFs/text, split into chunks, and store with embeddings.

Pipeline:
  raw docs (data/documents/) -> text extraction -> chunking -> embeddings -> vector store

We use a local sentence-transformer for embeddings (free, no API needed for the
retrieval half) and Claude only for the final answer generation. This is the
standard, cost-efficient RAG pattern: cheap local retrieval, pay only for generation.

Run: python src/ingest.py
"""
import os
import json
import pickle
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DOCS_DIR = DATA_DIR / "documents"
STORE_PATH = DATA_DIR / "vector_store.pkl"

CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 150    # overlap so we don't cut sentences mid-idea


def extract_text(path):
    """Extract text from a PDF or plain-text/markdown file."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise SystemExit("Install pypdf: pip install pypdf")
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append((i + 1, text))
        return pages
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [(1, text)]


def chunk_text(text):
    """Split text into overlapping chunks on a character window."""
    chunks = []
    start = 0
    text = " ".join(text.split())  # normalise whitespace
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_store():
    from sentence_transformers import SentenceTransformer

    if not DOCS_DIR.exists() or not any(DOCS_DIR.iterdir()):
        raise SystemExit(f"No documents found in {DOCS_DIR}. "
                         f"Run scripts/download_frameworks.py first.")

    print("Loading embedding model (first run downloads ~90MB)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    records = []
    for doc_path in sorted(DOCS_DIR.iterdir()):
        if doc_path.suffix.lower() not in (".pdf", ".txt", ".md"):
            continue
        print(f"Ingesting {doc_path.name}...")
        for page_num, page_text in extract_text(doc_path):
            for chunk in chunk_text(page_text):
                records.append({
                    "source": doc_path.name,
                    "page": page_num,
                    "text": chunk,
                })

    print(f"Created {len(records)} chunks. Embedding...")
    texts = [r["text"] for r in records]
    embeddings = model.encode(texts, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=True)

    store = {"records": records, "embeddings": embeddings}
    with open(STORE_PATH, "wb") as f:
        pickle.dump(store, f)
    print(f"\nVector store saved to {STORE_PATH}")
    print(f"{len(records)} chunks from "
          f"{len(set(r['source'] for r in records))} documents.")


if __name__ == "__main__":
    build_store()

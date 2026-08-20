"""Retrieval + answer generation (the RAG core).

query -> embed query -> cosine similarity search -> top-k chunks -> Claude answers
with those chunks as context, citing the source document and page.

The prompt is engineered so Claude ONLY answers from the retrieved context and
says so when the answer isn't present - this is what makes RAG trustworthy and
is the single most important thing to get right (and to talk about in interviews).

Env:
  ANTHROPIC_API_KEY  - your key from console.anthropic.com
"""
import os
from dotenv import load_dotenv
load_dotenv()
import pickle
from pathlib import Path

import numpy as np

STORE_PATH = Path(__file__).resolve().parents[1] / "data" / "vector_store.pkl"
MODEL_ID = "claude-sonnet-5"
TOP_K = 4

_model = None
_store = None


def _load():
    global _model, _store
    if _store is None:
        with open(STORE_PATH, "rb") as f:
            _store = pickle.load(f)
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model, _store


def retrieve(query, k=TOP_K):
    """Return the top-k most relevant chunks for a query."""
    model, store = _load()
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = store["embeddings"] @ q_emb  # cosine (embeddings are normalized)
    top_idx = np.argsort(sims)[::-1][:k]
    results = []
    for idx in top_idx:
        rec = store["records"][idx]
        results.append({
            "text": rec["text"],
            "source": rec["source"],
            "page": rec["page"],
            "score": float(sims[idx]),
        })
    return results


def build_prompt(query, chunks):
    context = "\n\n".join(
        f"[Source: {c['source']}, page {c['page']}]\n{c['text']}"
        for c in chunks
    )
    return f"""You are a security documentation assistant. Answer the user's question using ONLY the context below, which comes from official security frameworks.

Rules:
- Answer only from the provided context. Do not use outside knowledge.
- If the context does not contain the answer, say so plainly.
- Cite the source document and page number for each claim, like (NIST SP 800-53, p.12).
- Be concise and practical.

Context:
{context}

Question: {query}

Answer:"""


def answer(query, k=TOP_K):
    """Retrieve context and generate a cited answer with Claude."""
    chunks = retrieve(query, k)

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        # Retrieval-only fallback so the pipeline is demoable without a key
        preview = "\n\n".join(
            f"- ({c['source']}, p.{c['page']}, score {c['score']:.2f}) {c['text'][:200]}..."
            for c in chunks
        )
        return (f"[No ANTHROPIC_API_KEY set - showing retrieved context only]\n\n"
                f"Top {len(chunks)} relevant passages for: '{query}'\n\n{preview}"), chunks

    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)
    prompt = build_prompt(query, chunks)
    resp = client.messages.create(
        model=MODEL_ID,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text, chunks


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is multi-factor authentication and when is it required?"
    print(f"Q: {q}\n")
    ans, sources = answer(q)
    print(ans)
    print("\n--- Retrieved from ---")
    for s in sources:
        print(f"  {s['source']} p.{s['page']} (score {s['score']:.2f})")

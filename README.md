# Security Document Q&A Assistant (RAG)

Ask plain-English questions about security frameworks and get answers grounded in the source documents, with citations. Built with Retrieval-Augmented Generation (RAG): local embeddings for retrieval, Claude for generation.

Project 4 of a security-analytics portfolio. This is the AI-forward project — it demonstrates embeddings, vector search, and LLM integration, the most in-demand skills in data/AI hiring right now.

## What it does
Point it at public security frameworks (NIST, CIS, etc.), ask something like *"How should we respond to a ransomware incident?"*, and it retrieves the most relevant passages and has Claude answer using only those passages — citing the document and page. No hallucinated policy.

## Why RAG (and why this design)
- **Grounded answers** — the model answers only from retrieved context, so it can't invent policy. The system prompt enforces this and tells it to say when the answer isn't in the docs.
- **Cheap + private retrieval** — embeddings run locally with a small open-source model (`all-MiniLM-L6-v2`); you only pay for the final generation call.
- **Citations** — every answer points back to the source document and page, which is what makes it trustworthy for security use.

## Architecture
```
PDFs/text (data/documents/)
      │  extract + chunk (800 chars, 150 overlap)
      ▼
local embeddings (sentence-transformers)  ──►  vector store (pickle)
      │
user question ──► embed ──► cosine top-k ──► Claude (claude-sonnet-5) ──► cited answer
```

## Setup
```bash
pip install -r requirements.txt

# 1. Get the documents (public NIST frameworks)
python scripts/download_frameworks.py

# 2. Build the vector store (first run downloads a ~90MB embedding model)
python src/ingest.py

# 3a. Ask from the command line
export ANTHROPIC_API_KEY=sk-...        # from console.anthropic.com
python src/rag.py "What is the principle of least privilege?"

# 3b. Or launch the web UI
streamlit run src/app.py
```

Without an API key the pipeline still runs in **retrieval-only mode** (shows the passages it would send to Claude) — useful for testing the search half for free.

## Tests
```bash
python tests/test_pipeline.py
```
Covers chunking, overlap, cosine retrieval ranking, prompt grounding, and the no-key fallback.

## Project structure
- `scripts/download_frameworks.py` — fetch public NIST framework PDFs
- `src/ingest.py` — extract, chunk, embed, and store documents
- `src/rag.py` — retrieval + grounded answer generation (the RAG core)
- `src/app.py` — Streamlit web UI with example questions and source viewer
- `tests/test_pipeline.py` — pipeline logic tests

## Limitations
- Retrieval quality depends on chunk size; 800/150 is a sensible default, not tuned per corpus
- `all-MiniLM-L6-v2` is small and fast but not the strongest embedder — swappable for a larger one
- No re-ranking step; a cross-encoder re-ranker would improve precision on ambiguous queries
- Answers are only as current as the documents ingested

## Next steps
- Add a cross-encoder re-ranker for better retrieval precision
- Support conversational follow-ups (chat history in the prompt)
- Add evaluation: a set of Q&A pairs to measure retrieval hit-rate and answer quality

import sys, pickle
import numpy as np
from pathlib import Path
sys.path.insert(0, "src")

# Test 1: chunking
import ingest
sample = "word " * 500  # 2500 chars
chunks = ingest.chunk_text(sample)
assert len(chunks) > 1, "should split long text"
assert all(len(c) <= ingest.CHUNK_SIZE for c in chunks), "chunks within size"
print(f"PASS chunking: {len(chunks)} chunks from 2500 chars")

# Test 2: overlap works (consecutive chunks share text)
text = "".join(chr(65 + i % 26) for i in range(2000))
ch = ingest.chunk_text(text)
# with overlap, end of chunk[0] should appear at start region of chunk[1]
overlap_region = ch[0][-ingest.CHUNK_OVERLAP:]
assert overlap_region[:20] in ch[1], "overlap preserved"
print(f"PASS overlap: {ingest.CHUNK_OVERLAP}-char overlap preserved between chunks")

# Test 3: retrieval math with a fake store (cosine similarity ranking)
# build 3 fake normalized embeddings
recs = [
    {"source": "a.txt", "page": 1, "text": "multi factor authentication MFA"},
    {"source": "b.txt", "page": 1, "text": "ransomware incident response"},
    {"source": "c.txt", "page": 1, "text": "password length requirements"},
]
# fake embeddings: identity-ish vectors
embs = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
])
store = {"records": recs, "embeddings": embs}
Path("data").mkdir(exist_ok=True)
with open("data/vector_store.pkl", "wb") as f:
    pickle.dump(store, f)

# monkeypatch rag's model with a fake that returns query embedding
import rag
class FakeModel:
    def encode(self, texts, **kw):
        # query about MFA -> closest to first vector
        return np.array([[0.9, 0.1, 0.0]])
rag._model = FakeModel()
rag._store = store

results = rag.retrieve("what about MFA", k=2)
assert results[0]["source"] == "a.txt", f"top result should be a.txt, got {results[0]['source']}"
print(f"PASS retrieval: top hit = {results[0]['source']} (score {results[0]['score']:.2f})")

# Test 4: prompt construction includes citations format + context
prompt = rag.build_prompt("test question", results)
assert "Source:" in prompt and "test question" in prompt
assert "ONLY the context" in prompt, "grounding instruction present"
print("PASS prompt: grounding + citation instructions present")

# Test 5: no-API-key fallback returns retrieval preview
import os
os.environ.pop("ANTHROPIC_API_KEY", None)
ans, srcs = rag.answer("MFA question", k=2)
assert "retrieved context only" in ans.lower()
assert len(srcs) == 2
print("PASS fallback: retrieval-only mode works without API key")

print("\nAll logic tests passed.")

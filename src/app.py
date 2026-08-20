"""Streamlit web UI for the security document Q&A assistant.

Run: streamlit run src/app.py
"""
import streamlit as st
import rag

st.set_page_config(page_title="Security Docs Q&A", page_icon="🔒", layout="wide")

st.title("🔒 Security Document Q&A Assistant")
st.caption("Ask questions about security frameworks. Answers are grounded in the "
           "source documents and cited — no hallucinated policy.")

with st.sidebar:
    st.header("About")
    st.write("A Retrieval-Augmented Generation (RAG) assistant over public "
             "security frameworks (NIST, MITRE ATT&CK, CIS).")
    st.write("**How it works:**")
    st.write("1. Your question is embedded and matched against document chunks")
    st.write("2. The most relevant passages are retrieved")
    st.write("3. Claude answers using only those passages, with citations")
    k = st.slider("Passages to retrieve", 2, 8, 4)
    st.divider()
    st.caption("Built by Mazhar Imran")

# Example questions to get users started
examples = [
    "What is multi-factor authentication and when is it required?",
    "How should an organisation respond to a ransomware incident?",
    "What are the key access control principles?",
    "What is the principle of least privilege?",
]

st.write("**Try an example:**")
cols = st.columns(len(examples))
clicked = None
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        clicked = ex

query = st.text_input("Your question:", value=clicked or "")

if query:
    with st.spinner("Searching the frameworks and generating an answer..."):
        try:
            ans, sources = rag.answer(query, k=k)
        except FileNotFoundError:
            st.error("No vector store found. Run `python src/ingest.py` first.")
            st.stop()

    st.markdown("### Answer")
    st.markdown(ans)

    st.markdown("### Sources")
    for s in sources:
        with st.expander(f"{s['source']} — page {s['page']} (relevance {s['score']:.2f})"):
            st.write(s["text"])

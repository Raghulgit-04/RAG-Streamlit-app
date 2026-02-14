import streamlit as st
from ingest import load_documents, split_documents
from vector_store import create_vector_store, get_embeddings, load_vector_store
from rag import get_answer
import os

st.set_page_config(page_title="Simple RAG App", layout="wide")

st.title("📄 Retrieval-Augmented Generation (RAG)")
st.write("Ask questions from your uploaded documents.")

# ---------- Upload Documents ----------
uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    os.makedirs("data", exist_ok=True)

    for file in uploaded_files:
        with open(os.path.join("data", file.name), "wb") as f:
            f.write(file.getbuffer())

    st.success("Files uploaded successfully!")

    if st.button("🔄 Build Knowledge Base"):
        docs = load_documents()
        chunks = split_documents(docs)
        embeddings = get_embeddings()
        create_vector_store(chunks, embeddings)

        st.success("Vector Database Built!")

# ---------- Ask Questions ----------
st.divider()
query = st.text_input("Ask a question about your documents:")

if st.button("Ask") and query:
    with st.spinner("Retrieving answer..."):
        answer = get_answer(query)

    st.markdown(answer)



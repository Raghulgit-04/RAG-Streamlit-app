from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

from langchain_community.vectorstores import Chroma

def create_vector_store(chunks, embeddings):
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="db"
    )

    vectordb.persist()
    return vectordb

def load_vector_store(embeddings):
    return Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )

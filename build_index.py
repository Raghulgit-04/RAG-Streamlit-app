from ingest import load_documents, split_documents
from vector_store import create_vector_store, get_embeddings

docs = load_documents()
chunks = split_documents(docs)
embeddings = get_embeddings()

create_vector_store(chunks, embeddings)

print("✅ Index built successfully")

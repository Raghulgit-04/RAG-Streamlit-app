from vector_store import load_vector_store, get_embeddings

def get_answer(question):
    embeddings = get_embeddings()
    db = load_vector_store(embeddings)

    retriever = db.as_retriever(search_kwargs={"k": 3})

    # NEW API (replaces get_relevant_documents)
    docs = retriever.invoke(question)

    context = "\n\n".join([doc.page_content for doc in docs])

    answer = f"""
📚 Retrieved Context:
{context}

💡 Answer:
This answer is generated from your uploaded documents.
"""

    return answer


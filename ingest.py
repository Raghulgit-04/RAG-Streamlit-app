import os
from typing import List

# LangChain import compatibility: try the common locations for loaders
PyPDFLoader = None
TextLoader = None
try:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    PyPDFLoader = PyPDFLoader
    TextLoader = TextLoader
except Exception:
    try:
        from langchain_community.document_loaders.pdf import PyPDFLoader
    except Exception:
        PyPDFLoader = None
    try:
        from langchain_community.document_loaders.text import TextLoader
    except Exception:
        TextLoader = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    raise ImportError("RecursiveCharacterTextSplitter import failed. Please install a compatible langchain version.")


def load_documents(data_dir: str = "data") -> List:
    docs = []

    if not os.path.isdir(data_dir):
        return docs

    for file in os.listdir(data_dir):
        path = os.path.join(data_dir, file)

        if file.lower().endswith(".pdf"):
            if PyPDFLoader is None:
                raise ImportError("PyPDFLoader not available. Install a langchain version that provides PDF loaders.")
            loader = PyPDFLoader(path)
            docs.extend(loader.load())

        elif file.lower().endswith(".txt"):
            if TextLoader is None:
                # Try to import TextLoader on-demand as a last resort
                try:
                    from langchain_community.document_loaders import TextLoader as _TextLoader
                    loader = _TextLoader(path)
                except Exception:
                    raise ImportError("TextLoader not available. Install a langchain version that provides text loaders.")
            else:
                loader = TextLoader(path)

            docs.extend(loader.load())

    return docs


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    return splitter.split_documents(documents)


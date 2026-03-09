"""
This submodule configures and initializes the retriever for vector database queries.
Supports dynamic reload when user uploads a new document.
"""
import os
from DomainMind.VectorDB import VectorDB

USER_VECTORDB_0 = "data/user_vectordb_0"
USER_VECTORDB_1 = "data/user_vectordb_1"
DEFAULT_VECTORDB_DIR = "data/sampledoc_vectordb"

vectordb = VectorDB()


def _get_initial_persist_dir():
    """Use user vectordb (0 or 1) if either exists, else default."""
    if os.path.isdir(USER_VECTORDB_0):
        return USER_VECTORDB_0
    if os.path.isdir(USER_VECTORDB_1):
        return USER_VECTORDB_1
    return DEFAULT_VECTORDB_DIR


def _ensure_vectordb_exists():
    """If no vectordb exists, create from data/sample so app can start."""
    if os.path.isdir(USER_VECTORDB_0) or os.path.isdir(USER_VECTORDB_1) or os.path.isdir(DEFAULT_VECTORDB_DIR):
        return
    try:
        from DomainMind.DataLoad import PDFLoad
        loader = PDFLoad(dir="data/sample", chunk_size=1500, chunk_overlap=50)
        docs = loader.load_split()
        if docs:
            vectordb.create_vectorstore(docs, persist_directory=DEFAULT_VECTORDB_DIR)
    except Exception:
        pass


_ensure_vectordb_exists()
vectordb.load_vectorstore(persist_directory=_get_initial_persist_dir())
retriever = vectordb.create_retriever(k=2)


def get_retriever():
    """Return current retriever (used at answer time - no processing change)."""
    return retriever


def reload_retriever(persist_directory: str):
    """Reload vectordb and retriever from given directory. Used after user upload."""
    global retriever
    vectordb.load_vectorstore(persist_directory=persist_directory)
    retriever = vectordb.create_retriever(k=2)
"""
Processes user-uploaded PDF documents: saves file, replaces old document,
creates vector DB, and reloads the retriever. Runs automatically on upload.
"""
import os
import shutil
from DomainMind.DataLoad import PDFLoad
from DomainMind.VectorDB import VectorDB

USER_UPLOADS_DIR = "data/user_uploads"
USER_VECTORDB_PREFIX = "data/user_vectordb"
DEFAULT_VECTORDB_DIR = "data/sampledoc_vectordb"
_LAST_USER_DB_INDEX_FILE = "data/.last_user_vectordb_index"


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _get_next_user_vectordb_dir():
    """Use alternating dirs (0/1) to avoid deleting a folder that's still in use on Windows."""
    _ensure_dir("data")
    idx = 0
    if os.path.isfile(_LAST_USER_DB_INDEX_FILE):
        try:
            with open(_LAST_USER_DB_INDEX_FILE, "r") as f:
                idx = 1 - int(f.read().strip())  # alternate 0 <-> 1
        except Exception:
            pass
    with open(_LAST_USER_DB_INDEX_FILE, "w") as f:
        f.write(str(idx))
    return f"{USER_VECTORDB_PREFIX}_{idx}"


def _try_remove_old_user_vectordb(current_dir):
    """Try to remove the other user_vectordb (not in use). Ignore if locked (Windows)."""
    other_idx = 1 - int(os.path.basename(current_dir).split("_")[-1])
    other_dir = f"{USER_VECTORDB_PREFIX}_{other_idx}"
    if os.path.isdir(other_dir):
        try:
            shutil.rmtree(other_dir)
        except OSError:
            pass  # Ignore "file in use" on Windows


def process_uploaded_document(uploaded_file) -> tuple[bool, str]:
    """
    Process an uploaded PDF: remove old document, save new one, create vector DB, reload retriever.
    Called from Gradio when user uploads a file.

    Args:
        uploaded_file: Gradio file object (has .name with temp path) or file path string.

    Returns:
        (success: bool, message: str)
    """
    try:
        if uploaded_file is None:
            return False, "No file received."

        if isinstance(uploaded_file, dict):
            file_path = uploaded_file.get("name") or uploaded_file.get("path") or str(uploaded_file)
        elif hasattr(uploaded_file, "name"):
            file_path = uploaded_file.name
        else:
            file_path = str(uploaded_file)
        if not file_path or not os.path.isfile(file_path):
            return False, "Invalid file."

        if not file_path.lower().endswith(".pdf"):
            return False, "Only PDF files are supported."

        _ensure_dir(USER_UPLOADS_DIR)

        # Remove old document(s) from user_uploads
        for f in os.listdir(USER_UPLOADS_DIR):
            p = os.path.join(USER_UPLOADS_DIR, f)
            if os.path.isfile(p):
                os.remove(p)

        # Save new PDF to user_uploads
        dest_path = os.path.join(USER_UPLOADS_DIR, os.path.basename(file_path))
        shutil.copy2(file_path, dest_path)

        # Use alternating dir (user_vectordb_0 / user_vectordb_1) to avoid Windows file lock
        target_dir = _get_next_user_vectordb_dir()

        # Create vector DB from the new PDF
        pdf_loader = PDFLoad(dir=USER_UPLOADS_DIR, chunk_size=1500, chunk_overlap=50)
        split_docs = pdf_loader.load_split()

        if not split_docs:
            return False, "Could not extract text from PDF. Is it readable (not image-only)?"

        vector_db = VectorDB()
        vector_db.create_vectorstore(split_docs, persist_directory=target_dir)

        # Reload retriever to use new vectordb
        from DomainMind.RetrieverConfig import reload_retriever
        reload_retriever(target_dir)

        _try_remove_old_user_vectordb(target_dir)

        return True, f"Document uploaded successfully. You can now ask questions about it."

    except Exception as e:
        return False, f"Error: {str(e)}"

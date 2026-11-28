from pathlib import Path
import re
import pymupdf
from config import MEMORY_DIR
import hashlib


def read_file(path: str) -> str:
    """ provide the path for the file that you need to read """
    return Path(path).read_text(encoding="utf-8")


def read_pdf(path: str) -> str:
    """ provide the path of the pdf to read it """
    with pymupdf.open(path) as doc:
        return "\n".join(f"------Page {i}-------\n{page.get_text()}" for i,page in enumerate(doc))


def write(path,content: str) -> str:
    """ provide the path and the content that should be written in the target file  """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Saved content to {path}"


DOCS_DIR = MEMORY_DIR / "documents"

def load_document(path: str) -> dict:
    """Load a text or PDF document into the document-search index.

    Use this before searching a document. Pass the file's path; the result
    includes a ``doc_id`` that must be passed to ``search_document``.
    """
    text = read_pdf(path) if path.lower().endswith(".pdf") else read_file(path)
    doc_id = hashlib.sha1((str(path) + text).encode()).hexdigest()[:12]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    doc_path = DOCS_DIR / f"{doc_id}.txt"
    doc_path.write_text(text, encoding="utf-8")
    return {
        "doc_id": doc_id,
        "chars": len(text),
        "preview": text[:400],
    }


from functools import lru_cache
_DOC_PIPELINE_CACHE_SIZE = 4
@lru_cache(maxsize=_DOC_PIPELINE_CACHE_SIZE)
def _get_document_pipeline(doc_path: str, mtime_ns: int):
    # Lazy import also breaks the file_tools <-> rag_pipeline cycle.
    from relevantMemoryFetch.rag_pipeline import RagPipelineConnector
    
    return RagPipelineConnector(doc_path=doc_path, top_k=3)
    

def search_document(doc_id: str, query: str) -> list[dict]:
    """Retrieve the most relevant passages from a document loaded with load_document."""
    _DOC_ID_RE = re.compile(r"[0-9a-f]{12}")
    if not isinstance(doc_id, str) or not _DOC_ID_RE.fullmatch(doc_id):
        raise ValueError(f"Invalid doc_id: {doc_id!r}")

    doc_path = (DOCS_DIR / f"{doc_id}.txt").resolve()
    if DOCS_DIR.resolve() not in doc_path.parents:
        raise ValueError(f"Invalid doc_id: {doc_id!r}")
    if not doc_path.is_file():
        raise FileNotFoundError(f"No document loaded for doc_id {doc_id}")

    pipeline = _get_document_pipeline(str(doc_path), doc_path.stat().st_mtime_ns)
    return pipeline.query(query)["Top_relevant_memory_chunks"]
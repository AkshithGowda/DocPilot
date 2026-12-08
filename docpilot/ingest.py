"""Ingestion: document loaders -> text splitter -> embeddings -> FAISS vector store."""
from pathlib import Path

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader, WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE, INDEX_DIR, get_embeddings

LOADERS = {".pdf": PyPDFLoader, ".csv": CSVLoader, ".txt": TextLoader, ".md": TextLoader}

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],   # try paragraph, line, sentence, word
)


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    loader_cls = LOADERS.get(path.suffix.lower())
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {path.suffix}. Use PDF, CSV, TXT or MD.")
    kwargs = {"encoding": "utf-8"} if loader_cls in (TextLoader, CSVLoader) else {}
    docs = loader_cls(str(path), **kwargs).load()
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["type"] = path.suffix.lower().lstrip(".")
    return docs


def load_url(url: str) -> list[Document]:
    docs = WebBaseLoader(url).load()
    for d in docs:
        d.metadata["source"] = url
        d.metadata["type"] = "web"
    return docs


def split(docs: list[Document]) -> list[Document]:
    # CSV rows are already small, one row per document: keep them whole
    rows = [d for d in docs if d.metadata.get("type") == "csv"]
    text = [d for d in docs if d.metadata.get("type") != "csv"]
    chunks = splitter.split_documents(text) + rows
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


def load_index() -> FAISS | None:
    if (INDEX_DIR / "index.faiss").exists():
        # our own index file, written by save_index below
        return FAISS.load_local(str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True)
    return None


def save_index(store: FAISS) -> None:
    store.save_local(str(INDEX_DIR))


def add_documents(docs: list[Document]) -> int:
    """Split, embed and add to the persistent FAISS index. Returns number of chunks added."""
    chunks = split(docs)
    if not chunks:
        return 0
    store = load_index()
    if store is None:
        store = FAISS.from_documents(chunks, get_embeddings())
    else:
        store.add_documents(chunks)
    save_index(store)
    return len(chunks)


def list_sources() -> dict[str, int]:
    store = load_index()
    if store is None:
        return {}
    counts: dict[str, int] = {}
    for doc in store.docstore._dict.values():
        src = doc.metadata.get("source", "?")
        counts[src] = counts.get(src, 0) + 1
    return counts


def reset_index() -> None:
    for f in INDEX_DIR.glob("*"):
        f.unlink()

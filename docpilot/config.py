"""Settings and model factories (LLM + embeddings)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("USER_AGENT", "DocPilot/1.0")   # used by WebBaseLoader

DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "faiss_index"
for d in (UPLOAD_DIR, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")          # groq | ollama
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))       # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))
TOP_K = int(os.getenv("TOP_K", 4))


_embeddings = None


def get_embeddings():
    """Local sentence-transformers model: free, no API key, cached after first load."""
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            encode_kwargs={"normalize_embeddings": True},   # cosine similarity
        )
    return _embeddings


def get_llm(temperature: float = 0.0):
    """Chat model chosen by LLM_PROVIDER. Groq needs GROQ_API_KEY in .env."""
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=OLLAMA_MODEL, temperature=temperature)
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
                           "(free at console.groq.com), or set LLM_PROVIDER=ollama.")
    from langchain_groq import ChatGroq
    return ChatGroq(model=GROQ_MODEL, temperature=temperature)

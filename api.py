"""FastAPI back end. Run: uvicorn api:app --reload   (docs at http://127.0.0.1:8000/docs)"""
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from docpilot import agent, ingest, rag_chain
from docpilot.config import UPLOAD_DIR

app = FastAPI(title="DocPilot API", description="Agentic RAG over PDFs, web pages and CSVs")

ALLOWED = {".pdf", ".csv", ".txt", ".md"}
MAX_MB = 20


class UrlIn(BaseModel):
    url: str


class AskIn(BaseModel):
    question: str
    mode: str = "rag"            # rag | agent
    thread_id: str = "default"   # agent memory per conversation


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported type {ext}. Allowed: {sorted(ALLOWED)}")
    dest = UPLOAD_DIR / Path(file.filename).name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    if dest.stat().st_size > MAX_MB * 1024 * 1024:
        dest.unlink()
        raise HTTPException(413, f"File larger than {MAX_MB} MB")
    n = ingest.add_documents(ingest.load_file(dest))
    return {"file": dest.name, "chunks_added": n}


@app.post("/ingest/url")
def ingest_url(body: UrlIn):
    if not body.url.startswith(("http://", "https://")):
        raise HTTPException(400, "URL must start with http:// or https://")
    return {"url": body.url, "chunks_added": ingest.add_documents(ingest.load_url(body.url))}


@app.get("/sources")
def sources():
    return ingest.list_sources()


@app.post("/ask")
def ask(body: AskIn):
    try:
        if body.mode == "agent":
            return agent.chat(body.question, body.thread_id)
        return rag_chain.ask(body.question)
    except RuntimeError as e:
        raise HTTPException(400, str(e))


@app.delete("/index")
def reset():
    ingest.reset_index()
    return {"status": "index cleared"}

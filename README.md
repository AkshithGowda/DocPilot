# DocPilot: Agentic RAG over PDFs, web pages and CSVs

Chat with your documents. DocPilot indexes PDFs, CSVs, text files and web pages into a FAISS vector store, then answers questions **only from those documents, with citations**. It has two modes:

- **RAG chain** (LangChain LCEL): retrieve the top-k chunks, then answer from them with a grounded prompt.
- **Agent** (LangGraph): the LLM decides which tool to call (document search, CSV analysis, calculator), loops until it can answer, and remembers the conversation.

## Architecture

```
            ┌──────────── Ingestion ────────────┐
PDF/CSV/URL → Document loaders → Text splitter → Embeddings (MiniLM) → FAISS index (on disk)
                                                                         │
Question ──► RAG chain:  retriever → prompt template → LLM → answer + sources
         └─► Agent (LangGraph):  START → agent ⇄ tools → END
                tools: search_documents · list_documents · analyze_csv · calculator
                memory: MemorySaver checkpointer (per thread_id)
```

| LangChain piece | Where |
|---|---|
| Document loaders (PyPDF, CSV, Web, Text) | `docpilot/ingest.py` |
| Text splitter (RecursiveCharacterTextSplitter) | `docpilot/ingest.py` |
| Embeddings + vector store (HuggingFace + FAISS) | `docpilot/config.py`, `ingest.py` |
| Retriever (similarity and MMR) | `docpilot/rag_chain.py` |
| Prompt template + LCEL chain | `docpilot/rag_chain.py` |
| Tools + agent | `docpilot/agent.py` |
| LangGraph (StateGraph, ToolNode, conditional edges, memory) | `docpilot/agent.py` |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # then put your free Groq key in .env
```

Get a free API key at https://console.groq.com. Or run fully local with [Ollama](https://ollama.com): `ollama pull llama3.2:3b` and set `LLM_PROVIDER=ollama`.

## Run

```bash
streamlit run app.py            # UI at http://localhost:8501
uvicorn api:app --reload        # REST API, docs at http://127.0.0.1:8000/docs
```

Try it with `sample_docs/` (a sample employee handbook PDF and a sales CSV):
- RAG: "How many days of paid leave do employees get?"
- Agent: "Which product has the highest average revenue in sales_2026.csv?"
- Agent: "What is the meal limit per day, and what is that for a 5-day trip?" (search + calculator)

## API

| Method | Path | Body |
|---|---|---|
| POST | `/ingest/file` | multipart file (PDF, CSV, TXT, MD; max 20 MB) |
| POST | `/ingest/url` | `{"url": "https://..."}` |
| GET | `/sources` | indexed documents and chunk counts |
| POST | `/ask` | `{"question": "...", "mode": "rag" or "agent", "thread_id": "..."}` |
| DELETE | `/index` | clear the index |

## Evaluation and tests

```bash
python eval_retrieval.py 4      # hit rate@k and MRR on eval_set.json (no API key needed)
python -m pytest -q             # offline tests; the agent graph is tested with a scripted fake LLM
```

## Design choices

- **Grounded answers**: the prompt forbids answering outside the context and requires `[n]` citations, to reduce hallucination.
- **MMR retrieval** in the agent: relevant but less repetitive chunks.
- **CSV rows are not split**: each row stays one chunk; numeric questions go to the `analyze_csv` tool (pandas) instead of the LLM guessing.
- **Safe tools**: the calculator parses arithmetic with `ast` (no `eval`); `analyze_csv` only reads files in the upload folder and allows a fixed list of operations.
- **Local embeddings**: sentence-transformers runs on CPU, so indexing needs no API key.

## Limitations / next steps

- The sample eval set is small (12 questions on one handbook); real evaluation needs a larger set and answer-quality checks (for example RAGAS).
- No reranker yet (a cross-encoder would improve precision).
- Agent memory is in RAM (MemorySaver); use a SQLite or Postgres checkpointer to persist it.
- No authentication on the API.

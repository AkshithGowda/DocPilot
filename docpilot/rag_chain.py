"""Classic RAG chain built with LCEL: retriever -> prompt template -> LLM -> parser."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from .config import TOP_K, get_llm
from .ingest import load_index

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DocPilot, an assistant that answers ONLY from the provided context.\n"
     "Rules:\n"
     "- If the answer is not in the context, say \"I couldn't find that in the documents.\"\n"
     "- Cite sources inline like [1], [2] using the numbers in the context.\n"
     "- Be concise.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def format_docs(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        page = d.metadata.get("page")
        where = f"{d.metadata.get('source')}" + (f", page {page + 1}" if isinstance(page, int) else "")
        parts.append(f"[{i}] ({where})\n{d.page_content}")
    return "\n\n".join(parts)


def get_retriever(k: int = TOP_K, mmr: bool = False):
    store = load_index()
    if store is None:
        raise RuntimeError("No documents indexed yet. Add a PDF, CSV or URL first.")
    if mmr:   # Maximal Marginal Relevance: relevant but less repetitive chunks
        return store.as_retriever(search_type="mmr", search_kwargs={"k": k, "fetch_k": k * 4})
    return store.as_retriever(search_kwargs={"k": k})


def build_rag_chain(k: int = TOP_K, mmr: bool = False):
    retriever = get_retriever(k, mmr)
    answer = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
        | RAG_PROMPT
        | get_llm()
        | StrOutputParser()
    )
    # returns {"question", "docs", "answer"} so the UI can show citations
    return (
        RunnableParallel(docs=retriever, question=RunnablePassthrough())
        | RunnablePassthrough.assign(answer=answer)
    )


def ask(question: str, k: int = TOP_K, mmr: bool = False) -> dict:
    out = build_rag_chain(k, mmr).invoke(question)
    return {
        "answer": out["answer"],
        "sources": [
            {"n": i, "source": d.metadata.get("source"), "page": d.metadata.get("page"),
             "snippet": d.page_content[:300]}
            for i, d in enumerate(out["docs"], 1)
        ],
    }


retrieve_only = RunnableLambda(lambda q: get_retriever().invoke(q))

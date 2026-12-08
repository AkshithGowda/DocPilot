"""Agentic RAG with LangGraph: the LLM decides which tool to call, loops until it can answer.

Graph:  START -> agent --(tool calls?)--> tools -> agent ... -> END
State keeps the full message history; MemorySaver keeps it per conversation thread.
"""
import ast
import operator
from pathlib import Path
from typing import Annotated, TypedDict

import pandas as pd
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from .config import UPLOAD_DIR, get_llm
from .ingest import list_sources
from .rag_chain import format_docs, get_retriever

SYSTEM = (
    "You are DocPilot, a research assistant over the user's documents.\n"
    "- For questions about document content, call search_documents first; never invent facts.\n"
    "- For numbers in an uploaded CSV (averages, counts, top values), use analyze_csv.\n"
    "- For arithmetic, use calculator.\n"
    "- Cite sources like (file, page) from the tool results. If nothing relevant is found, say so."
)


# ---------- tools ----------
@tool
def search_documents(query: str) -> str:
    """Semantic search over all indexed documents (PDFs, web pages, CSV rows). Returns the most relevant chunks with sources."""
    docs = get_retriever(k=4, mmr=True).invoke(query)
    return format_docs(docs) if docs else "No relevant chunks found."


@tool
def list_documents() -> str:
    """List the documents currently indexed and how many chunks each has."""
    src = list_sources()
    return "\n".join(f"- {s}: {n} chunks" for s, n in src.items()) or "No documents indexed."


@tool
def analyze_csv(filename: str, operation: str, column: str = "", group_by: str = "") -> str:
    """Run a safe pandas operation on an uploaded CSV.
    operation: one of columns, describe, mean, sum, min, max, count, value_counts, groupby_mean.
    column: target column (not needed for columns/describe). group_by: column for groupby_mean."""
    path = UPLOAD_DIR / Path(filename).name          # only files in the upload folder
    if not path.exists():
        return f"CSV '{filename}' not found. Uploaded files: {[p.name for p in UPLOAD_DIR.glob('*.csv')]}"
    df = pd.read_csv(path)
    if operation == "columns":
        return f"{len(df)} rows. Columns: " + ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items())
    if operation == "describe":
        return df.describe(include="all").round(2).to_string()
    if column not in df.columns:
        return f"Column '{column}' not found. Columns: {list(df.columns)}"
    s = df[column]
    if operation in ("mean", "sum", "min", "max", "count"):
        return f"{operation}({column}) = {getattr(s, operation)()}"
    if operation == "value_counts":
        return s.value_counts().head(10).to_string()
    if operation == "groupby_mean":
        if group_by not in df.columns:
            return f"group_by column '{group_by}' not found."
        return df.groupby(group_by)[column].mean().round(2).sort_values(ascending=False).to_string()
    return f"Unknown operation '{operation}'."


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Only numbers and + - * / % ** are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like '(1200 - 950) / 950 * 100'."""
    try:
        return str(round(_safe_eval(ast.parse(expression, mode="eval").body), 6))
    except Exception as e:  # noqa: BLE001 - report the error back to the LLM
        return f"Error: {e}"


TOOLS = [search_documents, list_documents, analyze_csv, calculator]


# ---------- graph ----------
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_agent(llm=None):
    llm_with_tools = (llm or get_llm()).bind_tools(TOOLS)

    def agent_node(state: State):
        msgs = [SystemMessage(SYSTEM)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(msgs)]}

    g = StateGraph(State)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)   # tool calls -> "tools", else END
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=MemorySaver())


_agent = None


def chat(question: str, thread_id: str = "default", llm=None) -> dict:
    """Ask the agent. Same thread_id = it remembers earlier turns."""
    global _agent
    if _agent is None or llm is not None:
        _agent = build_agent(llm)
    result = _agent.invoke({"messages": [("user", question)]},
                           config={"configurable": {"thread_id": thread_id}, "recursion_limit": 12})
    msgs = result["messages"]
    # tools used during this turn (after the last user message)
    last_user = max(i for i, m in enumerate(msgs) if m.type == "human")
    steps = [{"tool": tc["name"], "args": tc["args"]}
             for m in msgs[last_user:] if m.type == "ai" for tc in (m.tool_calls or [])]
    return {"answer": msgs[-1].content, "steps": steps}

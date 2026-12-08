"""Offline tests: run without an API key by using a scripted fake chat model.
Run: python -m pytest -q   (or python tests/test_pipeline.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from docpilot import agent, ingest, rag_chain


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # fake model ignores tool schemas
        return self


def test_index_has_docs():
    assert ingest.list_sources(), "index is empty: ingest sample_docs first"


def test_retrieval_finds_leave_policy():
    docs = rag_chain.get_retriever(k=2).invoke("How many paid leave days do I get?")
    assert any("24 days" in d.page_content for d in docs)


def test_calculator_is_safe():
    assert agent.calculator.invoke({"expression": "(1200-950)/950*100"}).startswith("26.31")
    assert agent.calculator.invoke({"expression": "__import__('os')"}).startswith("Error")


def test_analyze_csv():
    out = agent.analyze_csv.invoke({"filename": "sales_2026.csv", "operation": "groupby_mean",
                                    "column": "revenue", "group_by": "product"})
    assert "Laptop" in out.splitlines()[1]   # laptops have the highest mean revenue


def test_agent_graph_calls_tool_then_answers():
    script = iter([
        AIMessage(content="", tool_calls=[{"name": "search_documents", "args": {"query": "notice period"}, "id": "c1"}]),
        AIMessage(content="The notice period is 60 days (acme_handbook.pdf)."),
    ])
    out = agent.chat("What is the notice period?", thread_id="t1", llm=FakeToolModel(messages=script))
    assert out["steps"][0]["tool"] == "search_documents"
    assert "60 days" in out["answer"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)

"""Retrieval evaluation: for each question, is the expected source in the top-k chunks?

Edit eval_set.json with your own questions, then run: python eval_retrieval.py
Reports hit rate@k and MRR (mean reciprocal rank). No LLM or API key needed.
"""
import json
import sys
from pathlib import Path

from docpilot.rag_chain import get_retriever

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
cases = json.loads(Path("eval_set.json").read_text(encoding="utf-8"))
retriever = get_retriever(k=K)

hits, rr = 0, 0.0
for c in cases:
    docs = retriever.invoke(c["question"])
    ranks = [i for i, d in enumerate(docs, 1) if c["expected_text"].lower() in d.page_content.lower()]
    rank = ranks[0] if ranks else None
    hits += rank is not None
    rr += 1 / rank if rank else 0
    print(f"{'HIT ' if rank else 'MISS'} rank={rank}  {c['question']}")

print(f"\nhit rate@{K}: {hits}/{len(cases)} = {hits / len(cases):.0%}   MRR: {rr / len(cases):.2f}")

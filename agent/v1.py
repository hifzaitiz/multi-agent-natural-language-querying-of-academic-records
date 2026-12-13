"""
V1: V0 plus schema linking. Only the relevant tables go into the prompt.

The single change from V0 is which tables the model sees. Everything else is
deliberately identical, so the V0-to-V1 difference in score measures schema
linking alone:

    same instructions   V0's system prompt, word for word
    same single call    one model call per question
    same handling       same JSON parsing, same execution through MCP,
                        same answer rendering, still no retry

Schema linking (retrieval/schema_index.py) runs locally and spends no model
tokens: embedding retrieval of the k nearest tables, plus semesters and the
user's own link table, plus the foreign-key bridge tables needed to join
them. Settings were chosen on the dev split by evals/retrieval_benchmark.py:
full index, k=8, expansion and extras on. On heldout questions that gives
every needed table 89.2% of the time, sending about 12 of 28 tables.

This answers RQ1: does supplying only the relevant tables beat supplying all
28? It also costs fewer tokens per question than V0, which matters on the
free tier.
"""

from __future__ import annotations

import asyncio
import json

from agent import llm, v0
from agent.mcp_client import ToolError, call
from retrieval.schema_index import SchemaIndex

# chosen on the dev split; see evals/retrieval_benchmark.py
INDEX_STYLE = "full"
K = 8
EXPAND = True
EXTRAS = True

_index: SchemaIndex | None = None
_tables: dict[str, dict] = {}


async def index() -> SchemaIndex:
    global _index
    if _index is None:
        schema = await call("get_schema")
        _tables.update({t["table"]: t for t in schema})
        _index = SchemaIndex(schema, style=INDEX_STYLE)
    return _index


async def linked_schema(question: str, role: str) -> tuple[list[str], str]:
    idx = await index()
    names = idx.link(question, K, EXPAND, role=role, extras=EXTRAS)
    if len(names) < 2:
        # k=8 never legitimately yields one table; the embedding search failed.
        # Fail loudly so the run is recorded as an error, not a wrong answer.
        raise RuntimeError(f"schema retrieval returned only {names}")
    # keep the catalogue order so the prompt reads the same way V0's does
    ordered = [t for t in _tables if t in set(names)]
    return ordered, v0.render_schema([_tables[t] for t in ordered])


async def answer(question: str, role: str, user_id: int) -> dict:
    tables, schema = await linked_schema(question, role)
    system = v0.SYSTEM.replace("{schema}", schema)
    user = v0.USER.format(role=role, user_id=user_id, question=question,
                          identity=await v0.identity_text(role, user_id))

    reply = await asyncio.to_thread(llm.complete, system, user)
    try:
        decision = v0.parse(reply)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"action": "answer", "sql": None, "tables": tables,
                "answer": f"The model's reply could not be understood ({exc})."}

    if decision["action"] != "answer":
        return {"action": decision["action"], "sql": None, "tables": tables,
                "answer": decision["message"]}
    if not decision["sql"]:
        return {"action": "answer", "sql": None, "tables": tables,
                "answer": "The model chose to answer but wrote no query."}
    try:
        result = await call("run_readonly_query", {"sql": decision["sql"]})
    except ToolError as exc:
        return {"action": "answer", "sql": decision["sql"], "tables": tables,
                "answer": f"The query failed: {exc}"}
    return {"action": "answer", "sql": decision["sql"], "tables": tables,
            "answer": v0.render_rows(result)}


def run(inputs: dict) -> dict:
    """LangSmith target: takes an example's inputs, returns the agent output."""
    return asyncio.run(answer(inputs["question"], inputs["role"], inputs["user_id"]))

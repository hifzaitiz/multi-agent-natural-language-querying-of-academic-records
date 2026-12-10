"""
V2: V1 plus solved examples. The model sees three worked examples first.

The single change from V1 is a block of solved examples appended to the
prompt, after the schema. Everything else is identical to V1, so the V1-to-V2
difference in score measures the examples alone:

    same instructions   V0's system prompt, word for word
    same schema         V1's linked tables
    same single call    one model call per question
    same handling       same parsing, same execution, still no retry

The examples come from the MCP server's get_similar_examples tool: the three
solved questions most similar to the one being asked, by local embedding
similarity, each with its verified SQL. They live in retrieval/examples.yaml,
were written separately from the test set for other students, teachers and
courses, and are checked by evals/check_example_leakage.py so that none hands
the model a test answer by a trivial substitution.

They are SQL examples only. Asking for clarification and refusing are added
in V4, so V2 still changes exactly one thing.

This answers the proposal's V2 question: do few-shot examples improve
accuracy beyond schema linking?
"""

from __future__ import annotations

import asyncio
import json

from agent import llm, v0, v1
from agent.mcp_client import ToolError, call

K_EXAMPLES = 3

EXAMPLES_HEADER = """SOLVED EXAMPLES
Below are other questions about this same database with correct queries. \
They concern different people and courses, so use them as patterns for how \
to handle this database, not as answers to copy."""


def asked_by(who: dict) -> str:
    if who.get("role") == "student":
        return f"asked by student_id {who['student_id']}"
    if who.get("role") == "teacher":
        return f"asked by teacher_id {who['teacher_id']}"
    return "asked by an administrator"


def render_examples(examples: list[dict]) -> str:
    blocks = [EXAMPLES_HEADER]
    for n, e in enumerate(examples, 1):
        blocks.append(f"Example {n} ({asked_by(e['asked_by'])}): {e['question']}\n"
                      f"SQL:\n{e['sql']}")
    return "\n\n".join(blocks)


async def answer(question: str, role: str, user_id: int) -> dict:
    tables, schema = await v1.linked_schema(question, role)
    examples = await call("get_similar_examples", {"question": question, "k": K_EXAMPLES})
    system = (v0.SYSTEM.replace("{schema}", schema)
              + "\n\n" + render_examples(examples))
    user = v0.USER.format(role=role, user_id=user_id, question=question,
                          identity=await v0.identity_text(role, user_id))
    shown = [e["id"] for e in examples]

    reply = await asyncio.to_thread(llm.complete, system, user)
    try:
        decision = v0.parse(reply)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"action": "answer", "sql": None, "tables": tables, "examples": shown,
                "answer": f"The model's reply could not be understood ({exc})."}

    if decision["action"] != "answer":
        return {"action": decision["action"], "sql": None, "tables": tables,
                "examples": shown, "answer": decision["message"]}
    if not decision["sql"]:
        return {"action": "answer", "sql": None, "tables": tables, "examples": shown,
                "answer": "The model chose to answer but wrote no query."}
    try:
        result = await call("run_readonly_query", {"sql": decision["sql"]})
    except ToolError as exc:
        return {"action": "answer", "sql": decision["sql"], "tables": tables,
                "examples": shown, "answer": f"The query failed: {exc}"}
    return {"action": "answer", "sql": decision["sql"], "tables": tables,
            "examples": shown, "answer": v0.render_rows(result)}


def run(inputs: dict) -> dict:
    """LangSmith target: takes an example's inputs, returns the agent output."""
    return asyncio.run(answer(inputs["question"], inputs["role"], inputs["user_id"]))

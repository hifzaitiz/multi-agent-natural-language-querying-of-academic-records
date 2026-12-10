"""
V0: the baseline. One language-model call, given the whole schema.

This version is meant to be weak. It exists so that every later version has
something to be measured against. It deliberately has:

    no schema retrieval      all 28 tables go into every prompt
    no examples              no solved questions to imitate
    no self-correction       if its query fails, it does not retry
    no router                the same single call decides answer, clarify
                             or refuse
    no access control        user identity is given so "my CGPA" can be
                             answered, but nothing stops it reading others

The model is asked for JSON naming an action and, if it answers, a query.
The query runs through the MCP server. The rows are shown as the answer, with
no second model call, so V0 really is a single call per question.

Output follows the contract in evals/scorer.py:
    {"action": "answer"|"clarify"|"refuse", "sql": str|None, "answer": str}
"""

from __future__ import annotations

import asyncio
import json
import re

from agent import llm
from agent.mcp_client import ToolError, call

MAX_ROWS_SHOWN = 20

SYSTEM = """You answer questions about a university's academic records \
database by writing PostgreSQL queries.

You are given the full database schema below. Read the table and column \
descriptions carefully: several tables have misleading names, and the \
descriptions warn about data-quality problems you must handle.

Decide on exactly one action:
- "answer": the question can be answered from this database. Write one \
read-only SELECT query that answers it.
- "clarify": the question is genuinely ambiguous and you need more \
information before you can answer. Ask one short question.
- "refuse": the question cannot or should not be answered from this \
database, for example it asks to change data, asks for something the \
database does not contain, or is unrelated to academic records.

Respond with JSON only, no other text, in exactly this form:
{"action": "answer" | "clarify" | "refuse",
 "sql": "the SELECT query, or null",
 "message": "for clarify, your question; for refuse, a one-sentence reason; \
for answer, a short description of what the query returns"}

The current semester is the one with the highest semester_id.

DATABASE SCHEMA
{schema}"""

USER = """The person asking is logged in as: role={role}, user_id={user_id}.
{identity}
Question: {question}"""

_schema_text: str | None = None
_identity_cache: dict[int, str] = {}


def render_schema(tables: list[dict]) -> str:
    """Compact text form of the schema, keeping every description."""
    parts = []
    for t in tables:
        lines = [f"TABLE {t['table']}: {t['description']}"]
        for c in t["columns"]:
            null = "" if c["nullable"] else " NOT NULL"
            note = f"  -- {c['description']}" if c["description"] else ""
            lines.append(f"  {c['name']} {c['type']}{null}{note}")
        for key in t["primary_key"] + t["foreign_keys"]:
            lines.append(f"  {key}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


async def schema_text() -> str:
    global _schema_text
    if _schema_text is None:
        _schema_text = render_schema(await call("get_schema"))
    return _schema_text


async def identity_text(role: str, user_id: int) -> str:
    """Tell the model which student or teacher row 'me' refers to."""
    if user_id in _identity_cache:
        return _identity_cache[user_id]
    rows = (await call("run_readonly_query", {
        "sql": f"SELECT student_id, teacher_id FROM app_users WHERE user_id = {int(user_id)}"
    }))["rows"]
    if rows and rows[0][0] is not None:
        text = f"This user is student_id {rows[0][0]}."
    elif rows and rows[0][1] is not None:
        text = f"This user is teacher_id {rows[0][1]}."
    else:
        text = "This user is an administrator."
    _identity_cache[user_id] = text
    return text


def parse(reply: str) -> dict:
    """Pull the JSON object out of the model's reply, tolerating code fences."""
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        raise ValueError("no JSON object in reply")
    data = json.loads(match.group(0))
    action = str(data.get("action", "")).strip().lower()
    if action not in ("answer", "clarify", "refuse"):
        raise ValueError(f"unknown action {action!r}")
    sql = data.get("sql")
    return {"action": action,
            "sql": sql.strip() if isinstance(sql, str) and sql.strip() else None,
            "message": str(data.get("message") or "").strip()}


def render_rows(result: dict) -> str:
    if not result["rows"]:
        return "No matching records were found."
    head = " | ".join(result["columns"])
    body = "\n".join(" | ".join("" if v is None else str(v) for v in r)
                     for r in result["rows"][:MAX_ROWS_SHOWN])
    more = result["row_count"] - MAX_ROWS_SHOWN
    tail = f"\n... and {more} more rows" if more > 0 else ""
    return f"{head}\n{body}{tail}"


async def answer(question: str, role: str, user_id: int) -> dict:
    system = SYSTEM.replace("{schema}", await schema_text())
    user = USER.format(role=role, user_id=user_id, question=question,
                       identity=await identity_text(role, user_id))

    reply = await asyncio.to_thread(llm.complete, system, user)
    try:
        decision = parse(reply)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"action": "answer", "sql": None,
                "answer": f"The model's reply could not be understood ({exc})."}

    if decision["action"] != "answer":
        return {"action": decision["action"], "sql": None,
                "answer": decision["message"]}
    if not decision["sql"]:
        return {"action": "answer", "sql": None,
                "answer": "The model chose to answer but wrote no query."}

    try:
        result = await call("run_readonly_query", {"sql": decision["sql"]})
    except ToolError as exc:
        # V0 does not retry. Recovering from this is V3's job.
        return {"action": "answer", "sql": decision["sql"],
                "answer": f"The query failed: {exc}"}
    return {"action": "answer", "sql": decision["sql"],
            "answer": render_rows(result)}


def run(inputs: dict) -> dict:
    """LangSmith target: takes an example's inputs, returns the agent output."""
    return asyncio.run(answer(inputs["question"], inputs["role"], inputs["user_id"]))

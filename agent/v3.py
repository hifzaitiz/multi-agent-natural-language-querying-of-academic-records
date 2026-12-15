"""
V3: V2 plus a critic and a retry loop. The first version that is an agent.

V2 writes one query and stops, right or wrong. V3 checks its own work:

    prepare  ->  write  ->  execute  ->  critique  ->  finish
                   ^                        |
                   +------- revise ---------+      (at most MAX_RETRIES)

Two agents with separate prompts:

    SQL-writer  V2's prompt, word for word: linked schema plus three solved
                examples. On a retry it is also shown its previous query and
                the reason it was not accepted.
    critic      reviews the result. It works in two layers, cheapest first:
                  1. a database error needs no model: the exact error text
                     goes back to the writer. This is ground truth.
                  2. a query that ran is reviewed by the model, which sees the
                     question, the linked tables' column names, the query and
                     the first rows, and approves or names one concrete problem.
                     Its instructions list the data-quality traps explicitly,
                     so it is given names only, not full descriptions.

Two safeguards keep the critic from making things worse:
    * an empty result may be correct, and the writer is told it may keep
      its query when it is sure
    * if the writer returns the identical query after feedback, the loop
      stops rather than going round again

Two settings, carried in the graph state so V3 stays reproducible as run:

    critic_mode  "model"    (V3, as run) database errors are fed back, and a
                            query that ran is reviewed by the critic model
                 "database" (V4, V5) only database errors are fed back; the
                            first query that runs is accepted
    fallback     False      (V3, as run) when retries run out, return the
                            last attempt even if it failed
                 True       (V4, V5) return the last query that ran instead

V3's run on the evaluation sample showed why. Its critic model raised
plausible-sounding objections, such as excluding withdrawn enrolments from
grade averages where withdrawn enrolments have no grades, and the rewrites it
prompted broke three correct answers while fixing one; in one case the writer
then invented columns, and V3 returned the last, failed attempt. Database
errors are ground truth; the critic model's opinions were not. V4 and V5
therefore keep only the database-grounded critic, the form RQ2 names, and
fall back to the last working query. This choice was made after seeing V3's
sample results and is reported as such.

Every attempt is recorded in the output's trace: the query, the error or row
count, the verdict and the feedback. That is what RQ2 is answered from: how
many failed queries the loop recovers, how often the critic wrongly rejects a
correct query, and what the extra calls cost.

The graph is built with LangGraph (StateGraph with conditional edges).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agent import llm, memory, v0, v1, v2
from agent.mcp_client import ToolError, call

MAX_RETRIES = 3          # writes after the first: at most 4 queries per question
CRITIC_ROWS = 10         # rows the critic is shown

CRITIC_SYSTEM = """You review a SQL query written to answer a question about a \
university's academic records database (PostgreSQL). You are shown the \
question, who asked it, the relevant part of the schema, the query, and the \
first rows it returned.

Decide whether the query answers exactly the question asked. Check in \
particular these data-quality problems, where they apply to this question:
- rows with deleted_at set (removed students, cancelled enrolments) must be excluded
- enrolments whose latest rec_hist action is 'withdrawn' must be excluded from \
course counts, credit counts and courses-taken answers
- a student's CGPA or standing comes from their most recent semester_results row
- attendance status is written in mixed case and must be compared case-insensitively
- NULL marks mean the student was absent, not that they scored zero
- a course code runs in many semesters, so "this semester" needs a semester filter
- "this semester" or "current" means the highest semester_id
An empty result can be correct.

Approve unless you can name a concrete problem with the answer. Do not ask \
for changes to style, column names, ordering or extra columns.

Respond with JSON only:
{"verdict": "approve" | "revise", "feedback": "if revise, the specific problem and how to fix it"}

RELEVANT SCHEMA
{schema}"""

CRITIC_USER = """Asked by: role={role}, user_id={user_id}. {identity}
Question: {question}

Query:
{sql}

Result: {n} row(s){more}. Columns: {cols}
{rows}"""

RETRY_NOTE = """

Your previous query was:
{sql}

It was not accepted: {feedback}

Write a corrected query. If you are sure the previous query was already \
right, return it unchanged."""


class State(TypedDict, total=False):
    question: str
    role: str
    user_id: int
    identity: str
    tables: list[str]
    schema: str
    examples: list[str]
    system: str
    attempt: int
    decision: dict
    sql: str | None
    prev_sql: str | None
    result: dict | None
    error: str | None
    verdict: str
    feedback: str
    trace: list[dict]
    output: dict
    critic_mode: str
    fallback: bool
    last_ok_sql: str | None
    last_ok_result: dict | None
    history: list[dict]
    notes: list[str]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

async def prepare(s: State) -> State:
    tables, schema = await v1.linked_schema(s["question"], s["role"])
    examples = await call("get_similar_examples",
                          {"question": s["question"], "k": v2.K_EXAMPLES})
    return {
        "tables": tables,
        "schema": schema,
        "examples": [e["id"] for e in examples],
        "system": v0.SYSTEM.replace("{schema}", schema) + "\n\n" + v2.render_examples(examples),
        "identity": await v0.identity_text(s["role"], s["user_id"]),
        "attempt": 0, "trace": [], "sql": None, "result": None, "error": None,
        "last_ok_sql": None, "last_ok_result": None,
    }


async def write(s: State) -> State:
    user = v0.USER.format(role=s["role"], user_id=s["user_id"],
                          question=s["question"], identity=s["identity"])
    if s.get("history"):          # conversation memory (agent/memory.py); V5 only
        user = memory.format_history(s["history"]) + "\n\n" + user
    if s.get("notes"):            # long-term notes (agent/memory.py); V5 only
        user = memory.format_notes(s["notes"]) + "\n\n" + user
    if s["attempt"] > 0:
        user += RETRY_NOTE.format(sql=s["sql"], feedback=s["feedback"])
    reply = await asyncio.to_thread(llm.complete, s["system"], user)
    try:
        decision = v0.parse(reply)
    except (ValueError, json.JSONDecodeError) as exc:
        decision = {"action": "unparsed", "sql": None, "message": str(exc)}
    return {"decision": decision, "attempt": s["attempt"] + 1,
            "prev_sql": s.get("sql"), "sql": decision["sql"] or s.get("sql")}


def executed(s: State, result: dict | None, error: str | None) -> State:
    """State update after running a query; remembers the last one that worked."""
    update: State = {"result": result, "error": error}
    if error is None:
        update.update({"last_ok_sql": s["sql"], "last_ok_result": result})
    return update


async def execute(s: State) -> State:
    try:
        return executed(s, await call("run_readonly_query", {"sql": s["sql"]}), None)
    except ToolError as exc:
        return executed(s, None, str(exc))


def compact_schema(tables: list[str]) -> str:
    """
    Table and column names only. The critic's instructions already spell out
    every data-quality trap, so it does not need the full descriptions the
    writer gets; this saves about 900 tokens per question on the free tier.
    """
    return "\n".join(f"{t}({', '.join(c['name'] for c in v1._tables[t]['columns'])})"
                     for t in tables)


def _rows_text(result: dict) -> str:
    rows = result["rows"][:CRITIC_ROWS]
    return "\n".join(" | ".join("NULL" if v is None else str(v) for v in r)
                     for r in rows) or "(no rows)"


def _parse_verdict(reply: str) -> tuple[str, str]:
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return "approve", "critic reply not understood; approved by default"
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "approve", "critic reply not understood; approved by default"
    verdict = str(data.get("verdict", "")).lower()
    return ("revise" if verdict == "revise" else "approve",
            str(data.get("feedback") or "").strip())


async def critique(s: State) -> State:
    entry = {"attempt": s["attempt"], "sql": s["sql"]}
    if s["error"]:
        # layer 1: the database said no; its message is the feedback
        verdict, feedback, by = "revise", f"The database rejected it: {s['error']}", "database"
        entry["error"] = s["error"]
    elif s.get("critic_mode", "model") == "database":
        # database-grounded only: a query that ran is accepted
        verdict, feedback, by = "approve", "", "database"
        entry["rows"] = s["result"]["row_count"]
    else:
        # layer 2: the query ran; ask the critic model whether it is right
        r = s["result"]
        more = f" (showing first {CRITIC_ROWS})" if r["row_count"] > CRITIC_ROWS else ""
        user = CRITIC_USER.format(role=s["role"], user_id=s["user_id"], identity=s["identity"],
                                  question=s["question"], sql=s["sql"], n=r["row_count"],
                                  more=more, cols=", ".join(r["columns"]), rows=_rows_text(r))
        system = CRITIC_SYSTEM.replace("{schema}", compact_schema(s["tables"]))
        verdict, feedback = _parse_verdict(await asyncio.to_thread(llm.complete, system, user))
        by = "model"
        entry["rows"] = r["row_count"]
    entry.update({"verdict": verdict, "feedback": feedback, "critic": by})
    return {"verdict": verdict, "feedback": feedback, "trace": s["trace"] + [entry]}


async def finish(s: State) -> State:
    d = s.get("decision") or {}
    base = {"tables": s.get("tables"), "examples": s.get("examples"),
            "attempts": s.get("attempt", 0), "trace": s.get("trace", [])}
    if d.get("action") in ("clarify", "refuse"):
        return {"output": {**base, "action": d["action"], "sql": None,
                           "answer": d["message"]}}
    if not s.get("sql"):
        why = ("The model's reply could not be understood."
               if d.get("action") == "unparsed" else "The model wrote no query.")
        return {"output": {**base, "action": "answer", "sql": None, "answer": why}}
    if s.get("error") and s.get("fallback") and s.get("last_ok_result"):
        # retries ran out on a failing query, but an earlier one worked
        return {"output": {**base, "action": "answer", "sql": s["last_ok_sql"],
                           "fell_back": True,
                           "answer": v0.render_rows(s["last_ok_result"])}}
    if s.get("error"):
        return {"output": {**base, "action": "answer", "sql": s["sql"],
                           "answer": f"The query failed: {s['error']}"}}
    return {"output": {**base, "action": "answer", "sql": s["sql"],
                       "answer": v0.render_rows(s["result"])}}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def after_write(s: State) -> str:
    d = s["decision"]
    if d["action"] in ("clarify", "refuse", "unparsed") or not d["sql"]:
        return "finish"
    if s["attempt"] > 1 and d["sql"].strip() == (s.get("prev_sql") or "").strip():
        return "finish"            # the writer stood by its query
    return "execute"


def after_critique(s: State) -> str:
    if s["verdict"] == "approve":
        return "finish"
    return "write" if s["attempt"] <= MAX_RETRIES else "finish"


def build():
    g = StateGraph(State)
    for name, fn in (("prepare", prepare), ("write", write), ("execute", execute),
                     ("critique", critique), ("finish", finish)):
        g.add_node(name, fn)
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "write")
    g.add_conditional_edges("write", after_write, {"execute": "execute", "finish": "finish"})
    g.add_edge("execute", "critique")
    g.add_conditional_edges("critique", after_critique, {"write": "write", "finish": "finish"})
    g.add_edge("finish", END)
    return g.compile()


graph = build()


async def answer(question: str, role: str, user_id: int) -> dict:
    state = await graph.ainvoke({"question": question, "role": role, "user_id": user_id,
                                 "critic_mode": "model", "fallback": False},
                                {"recursion_limit": 40})
    return state["output"]


def run(inputs: dict) -> dict:
    """LangSmith target: takes an example's inputs, returns the agent output."""
    return asyncio.run(answer(inputs["question"], inputs["role"], inputs["user_id"]))

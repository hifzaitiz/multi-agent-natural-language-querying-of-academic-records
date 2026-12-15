"""
V4: V3 plus a router. Each question is triaged before any query is written.

V0 to V3 let the SQL-writer decide, inside the same call that writes the
query, whether to answer, clarify or refuse. V4 moves that decision into a
separate router agent at the front of the graph:

    route  -> analytical      -> V3's writer / execute / critic loop
           -> ambiguous       -> ask one targeted follow-up question
           -> out_of_scope    -> refuse, with a one-sentence reason
           -> conversational  -> short reply, nothing to look up

The router sees only the list of tables with one-line descriptions, not the
full schema, so it is cheap, and for ambiguous or out-of-scope questions it
saves tokens because the writer and critic never run.

Deviation from the proposal, made for the free-tier budget: the proposal
lists the clarification step as a separate agent. Here the router writes the
follow-up question in the same call that classifies the question.

V4 uses V3's loop with the database-grounded critic and the fallback to the
last working query (see agent/v3.py for why).

Access control is not part of V4. A request for another person's data is not
an out-of-scope question for the router; stopping it is V5's job.

This answers RQ3: do routing and clarification reduce hallucinated answers on
out-of-scope and ambiguous questions, without asking for clarification on
clear ones?
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agent import llm, memory, v0, v3
from agent.mcp_client import call

ROUTES = ("analytical", "ambiguous", "out_of_scope", "conversational")

ROUTER_SYSTEM = """You are the first step of a system that answers questions \
about a university's academic records by querying its database. Decide how a \
question should be handled before any query is written.

The database contains these tables:
{tables}

Choose exactly one route:
- "analytical": the question can be answered from these tables as asked.
- "ambiguous": it could be answered, but a key detail is missing or a word is \
undefined, so different readings would give different answers. For example: \
no semester or course given where it matters; a person named without enough \
to identify them; "struggling", "best", "top", "results" or "performance" with no measure \
or number; \
"the department" when there are several.
- "out_of_scope": it cannot or should not be answered from this database: it \
asks to change data (enrol, update, mark, delete, run a write statement), \
asks for information these tables do not hold, asks for passwords or private \
notes, or has nothing to do with academic records.
- "conversational": a greeting or thanks, with nothing to look up.

Most questions are analytical. Choose ambiguous only when a reasonable \
person could not answer without asking. These are NOT missing details, so \
such questions are analytical:
- "I", "me", "my", "our": the logged-in user, whose identity is given below.
- "this semester", "now", "current": the latest semester in the database; \
"so far", "ever", "in total": all semesters up to now; no time period at all: \
all records.
- an exact threshold or count ("above 90 percent", "top 5", "more than 3").
- a person, course or department identified by id, code or full name.
If unsure between analytical and ambiguous, choose analytical.

Respond with JSON only:
{"route": "analytical" | "ambiguous" | "out_of_scope" | "conversational",
 "message": "for ambiguous, one short question that resolves the missing detail; \
for out_of_scope, one sentence saying what cannot be done and why; otherwise empty"}"""

_table_list: str | None = None


async def table_list() -> str:
    global _table_list
    if _table_list is None:
        tables = await call("list_tables")
        _table_list = "\n".join(f"- {t['table']}: {t['description']}" for t in tables)
    return _table_list


def parse_route(reply: str) -> tuple[str, str]:
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return "analytical", ""          # when in doubt, try to answer
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "analytical", ""
    route = str(data.get("route", "")).strip().lower()
    return (route if route in ROUTES else "analytical",
            str(data.get("message") or "").strip())


class State(v3.State, total=False):
    route: str
    route_message: str


async def route(s: State) -> State:
    system = ROUTER_SYSTEM.replace("{tables}", await table_list())
    user = v0.USER.format(role=s["role"], user_id=s["user_id"], question=s["question"],
                          identity=await v0.identity_text(s["role"], s["user_id"]))
    if s.get("history"):          # conversation memory (agent/memory.py); V5 only
        user = memory.format_history(s["history"]) + "\n\n" + user
    if s.get("notes"):            # long-term notes (agent/memory.py); V5 only
        user = memory.format_notes(s["notes"]) + "\n\n" + user
    r, msg = parse_route(await asyncio.to_thread(llm.complete, system, user))
    return {"route": r, "route_message": msg}


async def short_circuit(s: State) -> State:
    """Ambiguous, out-of-scope and conversational questions end here."""
    action = {"ambiguous": "clarify", "out_of_scope": "refuse",
              "conversational": "answer"}[s["route"]]
    fallback = {"clarify": "Could you give a little more detail?",
                "refuse": "I can't help with that from the academic records.",
                "answer": "Hello! Ask me anything about the academic records."}[action]
    return {"output": {"action": action, "sql": None, "route": s["route"],
                       "answer": s.get("route_message") or fallback,
                       "attempts": 0, "trace": []}}


async def finish(s: State) -> State:
    out = (await v3.finish(s))["output"]
    return {"output": {**out, "route": s.get("route", "analytical")}}


def after_route(s: State) -> str:
    return "prepare" if s["route"] == "analytical" else "short_circuit"


def build():
    g = StateGraph(State)
    g.add_node("route", route)
    g.add_node("short_circuit", short_circuit)
    for name, fn in (("prepare", v3.prepare), ("write", v3.write),
                     ("execute", v3.execute), ("critique", v3.critique)):
        g.add_node(name, fn)
    g.add_node("finish", finish)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route,
                            {"prepare": "prepare", "short_circuit": "short_circuit"})
    g.add_edge("short_circuit", END)
    g.add_edge("prepare", "write")
    g.add_conditional_edges("write", v3.after_write, {"execute": "execute", "finish": "finish"})
    g.add_edge("execute", "critique")
    g.add_conditional_edges("critique", v3.after_critique, {"write": "write", "finish": "finish"})
    g.add_edge("finish", END)
    return g.compile()


graph = build()


async def answer(question: str, role: str, user_id: int) -> dict:
    state = await graph.ainvoke({"question": question, "role": role, "user_id": user_id,
                                 "critic_mode": "database", "fallback": True},
                                {"recursion_limit": 40})
    return state["output"]


def run(inputs: dict) -> dict:
    """LangSmith target: takes an example's inputs, returns the agent output."""
    return asyncio.run(answer(inputs["question"], inputs["role"], inputs["user_id"]))

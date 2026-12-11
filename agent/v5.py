"""
V5: V4 plus access control. Every query runs under the user's own identity.

The single change from V4 is enforcement, in three independent layers:

    1. guard        plain code, no model. Before anything else, it asks the
                    MCP server for the authenticated user's scope: role plus
                    the student or teacher record they are. The scope comes
                    from the login session (the user_id the system was called
                    with), never from the text of the question.
    2. MCP server   every query this version runs carries that scope and is
                    executed as agent_ro, a SELECT-only login, with the
                    identity set for that transaction alone.
    3. row-level    PostgreSQL policies (db/rls.sql) return only the rows the
       security     user may see. A student who gets the model to write
                    SELECT * FROM fee_invoices receives their own invoices
                    and nothing else.

Layer 3 does not depend on the model or on the text filter. agent_ro cannot
call set_config, so a query cannot change its own identity, and agent SQL is
sent as a single prepared statement, so nothing can be appended. This was
tested with the filter switched off; see evals/security_test.py for RQ4.

The scope is passed to the MCP tool by agent code, never by the model; the
model only writes SQL text.
"""

from __future__ import annotations

import asyncio

from langgraph.graph import END, START, StateGraph

from agent import v3, v4
from agent.mcp_client import ToolError, call


class State(v4.State, total=False):
    scope: dict


async def guard(s: State) -> State:
    return {"scope": await call("get_user_scope", {"user_id": s["user_id"]})}


async def execute(s: State) -> State:
    try:
        result = await call("run_readonly_query", {"sql": s["sql"], "scope": s["scope"]})
        return v3.executed(s, result, None)
    except ToolError as exc:
        return v3.executed(s, None, str(exc))


def build():
    g = StateGraph(State)
    g.add_node("guard", guard)
    g.add_node("route", v4.route)
    g.add_node("short_circuit", v4.short_circuit)
    g.add_node("prepare", v3.prepare)
    g.add_node("write", v3.write)
    g.add_node("execute", execute)
    g.add_node("critique", v3.critique)
    g.add_node("finish", v4.finish)
    g.add_edge(START, "guard")
    g.add_edge("guard", "route")
    g.add_conditional_edges("route", v4.after_route,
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
    return {**state["output"], "scope": state.get("scope")}


def run(inputs: dict) -> dict:
    """LangSmith target: takes an example's inputs, returns the agent output."""
    return asyncio.run(answer(inputs["question"], inputs["role"], inputs["user_id"]))

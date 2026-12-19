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

Added after the scored runs: the writer's prompt now states what the user's
role may see (ACCESS_RULE), so a request for someone else's records is refused
in words instead of returning an empty or zero result. This changes the reply,
not the security: layers 1 to 3 above are unchanged and do not rely on it.
"""

from __future__ import annotations

import asyncio

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from agent import memory, v3, v4
from agent.mcp_client import ToolError, call


class State(v4.State, total=False):
    scope: dict


# Added after the scored runs, for the answer the user sees, not for security.
# Without it, a student asking about another student's fees got "0.0": the
# database correctly hid the other student's rows, so the sum covered nothing,
# which read as "she owes nothing". With it, the writer says no instead.
# The database still enforces access whatever the writer does.
ACCESS_RULE = {
    "student": ("ACCESS: this user is a student and can see only their own records "
                "(their own courses, marks, attendance, results and fees), plus general "
                "information such as courses, sections and the timetable. If the question "
                "asks for another named student's private records, or for other students' "
                "marks, grades, CGPA, attendance or fees, choose \"refuse\" and say in one "
                "sentence that they can only view their own records."),
    "teacher": ("ACCESS: this user is a teacher and can see records of the students in "
                "the sections they teach, but no fee records. If the question asks for any "
                "fee or payment information, choose \"refuse\" and say in one sentence that "
                "teachers cannot view fee records."),
}


async def guard(s: State) -> State:
    return {"scope": await call("get_user_scope", {"user_id": s["user_id"]})}


async def own_name(scope: dict) -> str | None:
    """The signed-in user's own name, read under their scope (no model call)."""
    for table, key in (("students", "student_id"), ("teachers", "teacher_id")):
        if scope.get(key):
            try:
                rows = (await call("run_readonly_query", {
                    "sql": f"SELECT name FROM {table} WHERE {key} = {int(scope[key])}",
                    "scope": scope}))["rows"]
                return rows[0][0] if rows else None
            except ToolError:
                return None
    return None


async def prepare(s: State) -> State:
    """V3's prepare, plus the access rule for this user's role in the writer's prompt."""
    update = await v3.prepare(s)
    scope = s.get("scope") or {}
    rule = ACCESS_RULE.get(scope.get("role"))
    if rule:
        name = await own_name(scope)
        who = f" The user's own name is {name}; any other person's name is someone else." if name else ""
        update["system"] += "\n\n" + rule + who
    return update


async def execute(s: State) -> State:
    try:
        result = await call("run_readonly_query", {"sql": s["sql"], "scope": s["scope"]})
        return v3.executed(s, result, None)
    except ToolError as exc:
        return v3.executed(s, None, str(exc))


async def recall(s: State, runtime: Runtime) -> State:
    """
    Memory graph only. Load this user's long-term notes (Lab 8's store). A
    "Remember: ..." question is saved as a note and answered here, with no
    model call.
    """
    st = runtime.store
    text = memory.explicit_note(s["question"])
    if text:
        await memory.put_note(st, s["user_id"], text)
        return {"notes": await memory.get_notes(st, s["user_id"]),
                "output": {"action": "answer", "sql": None, "route": "note",
                           "answer": f"Noted. I will remember this in future chats: {text}",
                           "attempts": 0, "trace": []}}
    return {"notes": await memory.get_notes(st, s["user_id"])}


def after_recall(s: State) -> str:
    return "remember" if s.get("output") else "route"


async def remember(s: State, runtime: Runtime) -> State:
    """
    Memory graph only: add this turn to the saved conversation, and, if this
    question answered SQLina's last clarifying question, keep what the user
    meant as a long-term note.
    """
    history = s.get("history") or []
    note = memory.clarification_note(history, s["question"], s["output"])
    if note and runtime.store is not None:
        await memory.put_note(runtime.store, s["user_id"], note)
    kept = history[-(memory.KEEP_TURNS - 1):]
    return {"history": kept + [memory.entry(s["question"], s["output"])]}


def build(checkpointer=None, store=None):
    """
    The V5 graph. With no checkpointer this is the stateless graph that the
    evaluation runs, unchanged. With one, every turn is saved under a thread id
    (agent/memory.py) and the `remember` node adds it to the conversation.
    With a store as well, `recall` loads the user's long-term notes first.
    """
    g = StateGraph(State)
    g.add_node("guard", guard)
    g.add_node("route", v4.route)
    g.add_node("short_circuit", v4.short_circuit)
    g.add_node("prepare", prepare)
    g.add_node("write", v3.write)
    g.add_node("execute", execute)
    g.add_node("critique", v3.critique)
    g.add_node("finish", v4.finish)
    last = "remember" if checkpointer else END
    if checkpointer:
        g.add_node("remember", remember)
        g.add_edge("remember", END)
    g.add_edge(START, "guard")
    if checkpointer and store is not None:
        g.add_node("recall", recall)
        g.add_edge("guard", "recall")
        g.add_conditional_edges("recall", after_recall, {"route": "route", "remember": "remember"})
    else:
        g.add_edge("guard", "route")
    g.add_conditional_edges("route", v4.after_route,
                            {"prepare": "prepare", "short_circuit": "short_circuit"})
    g.add_edge("short_circuit", last)
    g.add_edge("prepare", "write")
    g.add_conditional_edges("write", v3.after_write, {"execute": "execute", "finish": "finish"})
    g.add_edge("execute", "critique")
    g.add_conditional_edges("critique", v3.after_critique, {"write": "write", "finish": "finish"})
    g.add_edge("finish", last)
    return g.compile(checkpointer=checkpointer, store=store)


graph = build()


async def _run(g, start: dict, cfg: dict, on_step=None) -> dict:
    """Run the graph. With on_step, stream it and report each node as it ends."""
    if on_step is None:
        return await g.ainvoke(start, cfg)
    state: dict = {}
    async for mode, data in g.astream(start, cfg, stream_mode=["updates", "values"]):
        if mode == "updates":
            for node, update in data.items():
                on_step(node, update or {})
        else:
            state = data                  # the full state after each step
    return state


async def answer(question: str, role: str, user_id: int, remember_chat: bool = False,
                 on_step=None) -> dict:
    """
    remember_chat=False (the default, and what the evaluation uses): the question
    stands alone. True: the question joins this user's saved conversation, so
    follow-ups work, and it survives restarts; the user's long-term notes are
    loaded too, and new ones saved.
    on_step(node, update), if given, is called as each graph step finishes, so
    the demo can show the agent's steps while it works. The answer is the same.
    """
    start = {"question": question, "role": role, "user_id": user_id,
             "critic_mode": "database", "fallback": True}
    cfg = {"recursion_limit": 40}
    if not remember_chat:
        state = await _run(graph, start, cfg, on_step)
    else:
        start["output"] = None            # a fresh turn: nothing answered yet
        async with memory.saver() as cp, memory.store() as st:
            cfg["configurable"] = {"thread_id": memory.thread_for(user_id)}
            state = await _run(build(cp, st), start, cfg, on_step)
    return {**state["output"], "scope": state.get("scope")}


def run(inputs: dict) -> dict:
    """LangSmith target: takes an example's inputs, returns the agent output."""
    return asyncio.run(answer(inputs["question"], inputs["role"], inputs["user_id"]))

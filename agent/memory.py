"""
Conversation memory for the agent, built the way Lab 6 teaches it.

    checkpointer   LangGraph saves the graph's state after every step, under a
                   thread id. We use SqliteSaver's async form, so the memory
                   survives restarts: it lives in a file, not in RAM.
    thread id      "user-<id>": one conversation per signed-in user. Two users
                   never share a thread, so one person's questions cannot
                   reach another person's prompt.

What is remembered is a short list of the user's recent turns (question, the
SQL that answered it, and the start of the answer). The router and the SQL
writer are shown that list, so a follow-up such as "and the semester before?"
can be understood.

What is NOT remembered, on purpose:
    * identity. The guard asks the MCP server who the user is on EVERY call,
      from the login, so nothing saved here can change a role or a student id.
    * access. Every query still runs as agent_ro under row-level security.

The evaluation does not use memory. V5's stateless graph (agent/v5.py, build()
with no checkpointer) is what evals/ runs, so every test question stays
independent and matches its ground truth. Memory is opt-in, per call, by
passing a thread id.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / ".memory" / "chats.db"          # git-ignored, like .usage/

KEEP_TURNS = 3          # recent turns shown to the model
SQL_CHARS = 300         # how much of each earlier query is shown
ANSWER_CHARS = 160      # how much of each earlier answer is shown

HEADER = ("Earlier in this conversation, with this same user. Use it only to "
          "understand follow-up questions such as \"and the semester before?\":")


def thread_for(user_id: int) -> str:
    return f"user-{int(user_id)}"


def _clip(text: str | None, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def entry(question: str, output: dict) -> dict:
    """One remembered turn, from the finished output of the graph."""
    return {"question": _clip(question, 300),
            "action": output.get("action", "answer"),
            "sql": _clip(output.get("sql"), SQL_CHARS) or None,
            "answer": _clip(output.get("answer"), ANSWER_CHARS)}


def format_history(history: list[dict] | None) -> str:
    """The block added to a prompt. Empty text when there is nothing yet."""
    if not history:
        return ""
    lines = [HEADER]
    for n, h in enumerate(history[-KEEP_TURNS:], 1):
        lines.append(f"{n}. Question: {h['question']}")
        if h.get("sql"):
            lines.append(f"   SQL: {h['sql']}")
        lines.append(f"   Outcome ({h['action']}): {h['answer']}")
    return "\n".join(lines)


def saver():
    """The async SQLite checkpointer, as an async context manager."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    DB_PATH.parent.mkdir(exist_ok=True)
    return AsyncSqliteSaver.from_conn_string(str(DB_PATH))


async def recall(user_id: int) -> list[dict]:
    """The turns currently remembered for this user (for the demo's sidebar)."""
    async with saver() as cp:
        got = await cp.aget_tuple({"configurable": {"thread_id": thread_for(user_id)}})
    if not got:
        return []
    return list(got.checkpoint.get("channel_values", {}).get("history") or [])


async def forget(user_id: int) -> None:
    """Delete this user's saved conversation."""
    async with saver() as cp:
        await cp.adelete_thread(thread_for(user_id))

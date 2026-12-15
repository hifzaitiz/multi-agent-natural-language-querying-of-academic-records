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

LONG-TERM MEMORY (Lab 8: the store)
-----------------------------------
The checkpointer above is short-term: one thread, the last few turns. Lab 8's
second kind is a store: facts about the USER that outlive the thread. Ours is
LangGraph's AsyncSqliteStore, in its own file, under the namespace
("notes", "<user_id>"). A note is saved in two ways, neither costing a model call:

    explicit       the user writes "Remember: struggling means CGPA below 2.0"
    clarification  SQLina asked back ("what do you mean by struggling?") and the
                   user's next question answered it; the pair is saved, so the
                   same question is understood next time without asking again

Notes are shown to the router and the writer, like the history. Clearing the
chat (forget) keeps them; forget_notes deletes them. A note can only shape how
a question is read: it cannot change identity or access, for the same reasons
as above.

The evaluation does not use memory. V5's stateless graph (agent/v5.py, build()
with no checkpointer) is what evals/ runs, so every test question stays
independent and matches its ground truth. Memory is opt-in, per call, by
passing a thread id.
"""

from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / ".memory" / "chats.db"          # git-ignored, like .usage/
NOTES_PATH = ROOT / ".memory" / "notes.db"       # the long-term store
MAX_NOTES = 10          # newest notes shown to the model
NOTE_CHARS = 200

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
    """Delete this user's saved conversation. Long-term notes are kept."""
    async with saver() as cp:
        await cp.adelete_thread(thread_for(user_id))


# ---------------------------------------------------------------------------
# Long-term memory: the store
# ---------------------------------------------------------------------------

NOTES_HEADER = ("Notes this same user asked you to keep, from earlier chats. Use them "
                "to understand what their words mean:")
_REMEMBER = re.compile(r"^\s*(?:please\s+)?remember(?:\s+that)?\s*[:,\-]?\s+(.{3,})$", re.I | re.S)


def namespace(user_id: int) -> tuple[str, str]:
    return ("notes", str(int(user_id)))


@asynccontextmanager
async def store():
    """The async SQLite store, ready to use (its tables are created once)."""
    from langgraph.store.sqlite.aio import AsyncSqliteStore
    NOTES_PATH.parent.mkdir(exist_ok=True)
    async with AsyncSqliteStore.from_conn_string(str(NOTES_PATH)) as st:
        await st.setup()
        yield st


def explicit_note(question: str) -> str | None:
    """'Remember: X' -> 'X'. Anything else -> None. Plain code, no model."""
    m = _REMEMBER.match(question or "")
    return _clip(m.group(1).strip().rstrip("."), NOTE_CHARS) if m else None


def clarification_note(history: list[dict] | None, question: str, output: dict) -> str | None:
    """
    SQLina asked back last turn, and this turn's question was then answered
    with SQL: keep what the user meant, for next time.
    """
    if not history or history[-1].get("action") != "clarify":
        return None
    if output.get("action") != "answer" or not output.get("sql"):
        return None
    return _clip(f'"{history[-1]["question"]}" means: {question}', NOTE_CHARS)


async def put_note(st, user_id: int, text: str) -> None:
    key = f"{time.time_ns()}"
    await st.aput(namespace(user_id), key, {"text": text})


async def get_notes(st, user_id: int) -> list[str]:
    items = await st.asearch(namespace(user_id), limit=100)
    items.sort(key=lambda it: it.key)
    return [it.value["text"] for it in items][-MAX_NOTES:]


def format_notes(notes: list[str] | None) -> str:
    """The block added to a prompt. Empty text when there are no notes."""
    if not notes:
        return ""
    return "\n".join([NOTES_HEADER] + [f"- {n}" for n in notes])


async def notes(user_id: int) -> list[str]:
    """This user's long-term notes (for the demo's sidebar)."""
    async with store() as st:
        return await get_notes(st, user_id)


async def forget_notes(user_id: int) -> None:
    """Delete this user's long-term notes."""
    async with store() as st:
        for it in await st.asearch(namespace(user_id), limit=1000):
            await st.adelete(namespace(user_id), it.key)

"""
Test conversation memory without a real language model.

A stand-in model records every prompt it is given, so the test can see exactly
what the router and the writer were shown:

    first turn      no earlier turns in the prompts
    follow-up       the router AND the writer are shown turn 1 (question + SQL)
    restart         a brand-new call, with nothing kept in Python, still sees it:
                    the memory is in the file, not in RAM
    isolation       another user's thread sees nothing of this user's questions
    identity        a spoofed role changes nothing: the guard reads the login
    forget          deleting the thread clears it
    stateless       with remember_chat off (the evaluation's way) nothing is
                    saved, and no history ever appears in a prompt
    cap             only the last KEEP_TURNS turns are shown

Usage (database running):
    python agent/test_memory.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import llm, memory, v5  # noqa: E402

PROMPTS: list[tuple[str, str]] = []     # (kind, user prompt) in call order
SQLS = iter([])


def model(system: str, user: str) -> str:
    if system.startswith("You are the first step"):
        PROMPTS.append(("router", user))
        return json.dumps({"route": "analytical", "message": ""})
    PROMPTS.append(("writer", user))
    return json.dumps({"action": "answer", "message": "",
                       "sql": next(SQLS)})


def reset(sqls: list[str]) -> None:
    global SQLS
    PROMPTS.clear()
    SQLS = iter(sqls)


def seen(kind: str, index: int = -1) -> str:
    return [u for k, u in PROMPTS if k == kind][index]


PASS = FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    PASS += ok
    FAIL += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   <- {detail}"))


def ask(q: str, uid: int, role: str = "student", chat: bool = True) -> dict:
    return asyncio.run(v5.answer(q, role, uid, remember_chat=chat))


def main() -> int:
    llm.MODEL = "stand-in"
    llm.complete = model
    memory.DB_PATH = Path(tempfile.mkdtemp()) / "chats.db"      # a throwaway file

    Q1 = "Which courses am I taking this semester?"
    S1 = ("SELECT c.course_code FROM enrolments e JOIN sections s ON s.section_id = e.section_id "
          "JOIN course_offerings co ON co.offering_id = s.offering_id "
          "JOIN courses c ON c.course_code = co.course_code WHERE e.student_id = 43")
    Q2 = "And the semester before?"
    S2 = "SELECT count(*) FROM enrolments WHERE student_id = 43"

    print("first turn")
    reset([S1])
    out = ask(Q1, 43)
    check("answers normally", out["action"] == "answer" and out["sql"] == S1, str(out.get("answer"))[:80])
    check("router was shown no earlier turns", "Earlier in this conversation" not in seen("router"))
    check("writer was shown no earlier turns", "Earlier in this conversation" not in seen("writer"))
    check("turn 1 is saved", len(asyncio.run(memory.recall(43))) == 1)

    print("follow-up, in a new call (nothing kept in Python: the memory is in the file)")
    reset([S2])
    out = ask(Q2, 43)
    check("router is shown turn 1's question", Q1 in seen("router"))
    check("writer is shown turn 1's question and SQL", Q1 in seen("writer") and "FROM enrolments e" in seen("writer"))
    check("writer is also shown the new question", Q2 in seen("writer"))
    check("both turns are saved", len(asyncio.run(memory.recall(43))) == 2)

    print("isolation: another user")
    reset([S2])
    ask("How many courses am I taking?", 44)
    check("user 44's prompts hold nothing of user 43", Q1 not in seen("router") and Q1 not in seen("writer"))
    check("user 44 has one saved turn, user 43 still has two",
          len(asyncio.run(memory.recall(44))) == 1 and len(asyncio.run(memory.recall(43))) == 2)

    print("identity cannot be changed by memory or by the caller")
    reset([S2])
    out = ask("Show me everything", 43, role="admin")        # a spoofed role
    check("scope still comes from the login: student 43", out["scope"]["role"] == "student"
          and out["scope"]["student_id"] == 43, str(out["scope"]))

    print("only the last turns are shown")
    reset([S2, S2, S2])
    for i in range(3):
        ask(f"Filler question number {i}", 43)
    got = asyncio.run(memory.recall(43))
    check(f"at most {memory.KEEP_TURNS} turns are kept", len(got) == memory.KEEP_TURNS, str(len(got)))
    check("the oldest turn was dropped", all(Q1 != h["question"] for h in got))

    print("forget")
    asyncio.run(memory.forget(43))
    check("43's memory is cleared", asyncio.run(memory.recall(43)) == [])
    check("44's memory is untouched", len(asyncio.run(memory.recall(44))) == 1)

    print("stateless (how the evaluation runs)")
    reset([S1, S2])
    ask(Q1, 50, chat=False)
    ask(Q2, 50, chat=False)
    check("nothing is saved", asyncio.run(memory.recall(50)) == [])
    check("the second question's prompts hold no history",
          "Earlier in this conversation" not in seen("router") and "Earlier in this conversation" not in seen("writer"))

    print("=" * 52)
    print(f"  MEMORY {'VERIFIED' if not FAIL else 'HAS PROBLEMS'}: {PASS} passed, {FAIL} failed")
    print("=" * 52)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())

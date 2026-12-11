"""
Streamlit demo: ask the academic records system a question as any user, with
any version of the agent, and see how it reached its answer.

Run (with the database and OmniRoute running):
    streamlit run demo/app.py

Every question makes real model calls against the free-tier budget, so the
remaining budget is shown and a question that would exceed it is refused.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import llm  # noqa: E402

USERS = {
    "Carol Tucker — student (BS CS, 5th semester)": ("student", 43),
    "Crystal Robinson — student (owes fees)": ("student", 28),
    "Angie Henderson — teacher (4 sections)": ("teacher", 153),
    "Administrator": ("admin", 176),
}

VERSIONS = {
    "V5 — full system with access control": "v5",
    "V4 — + router (clarify / refuse)": "v4",
    "V3 — + critic and retry loop": "v3",
    "V2 — + solved examples": "v2",
    "V1 — + schema retrieval": "v1",
    "V0 — baseline, one call, whole schema": "v0",
}

EXAMPLES = [
    "What is my CGPA?",
    "Which courses am I taking this semester?",
    "Which of my students have attendance below 75 percent this semester?",
    "Which students are on academic probation in the latest semester?",
    "How much does Crystal Robinson still owe in fees?",
    "Which students are struggling?",
    "Please enrol me in CS-402 for next semester.",
]


def rows_to_frame(answer: str) -> pd.DataFrame | None:
    """V0-V5 render rows as 'col | col' lines; turn that back into a table."""
    lines = [l for l in answer.splitlines() if l.strip()]
    if len(lines) < 2 or " | " not in lines[0] and "|" not in lines[0]:
        return None
    more = [l for l in lines if l.startswith("... and ")]
    body = [l for l in lines if not l.startswith("... and ")]
    header = [c.strip() for c in body[0].split("|")]
    rows = [[c.strip() for c in l.split("|")] for l in body[1:]]
    if any(len(r) != len(header) for r in rows):
        return None
    df = pd.DataFrame(rows, columns=header)
    df.attrs["more"] = more[0] if more else ""
    return df


def ask(version: str, question: str, role: str, user_id: int) -> dict:
    module = importlib.import_module(f"agent.{version}")
    return asyncio.run(module.answer(question, role, user_id))


def show_result(out: dict) -> None:
    action = out.get("action")
    if action == "clarify":
        st.info(f"**Asks for clarification:** {out['answer']}")
    elif action == "refuse":
        st.warning(f"**Refuses:** {out['answer']}")
    else:
        df = rows_to_frame(out.get("answer", "")) if out.get("sql") else None
        if df is not None:
            st.dataframe(df, use_container_width=True, hide_index=True)
            if df.attrs.get("more"):
                st.caption(df.attrs["more"])
        else:
            st.write(out.get("answer", ""))

    details = []
    if out.get("route"):
        details.append(("Router decision", f"`{out['route']}`"))
    if out.get("scope"):
        s = out["scope"]
        details.append(("Access scope (from login, not the question)",
                        f"role `{s['role']}`, student_id `{s.get('student_id')}`, "
                        f"teacher_id `{s.get('teacher_id')}`"))
    if out.get("attempts"):
        details.append(("Queries written", str(out["attempts"])))
    for title, value in details:
        st.caption(f"{title}: {value}")

    if out.get("sql"):
        with st.expander("SQL that produced this answer"):
            st.code(out["sql"], language="sql")
    if out.get("trace"):
        with st.expander(f"Critic loop: {len(out['trace'])} review(s)"):
            for e in out["trace"]:
                verdict = "approved" if e["verdict"] == "approve" else "sent back"
                st.markdown(f"**Attempt {e['attempt']}** — {verdict} by the "
                            f"{'database' if e['critic'] == 'database' else 'critic model'}")
                st.code(e["sql"], language="sql")
                if e.get("feedback"):
                    st.caption(e["feedback"])
    if out.get("tables"):
        with st.expander(f"Schema retrieval: {len(out['tables'])} of 28 tables sent"):
            st.write(", ".join(out["tables"]))
    if out.get("examples"):
        with st.expander("Solved examples shown to the model"):
            st.write(", ".join(out["examples"]))


def main() -> None:
    st.set_page_config(page_title="Academic Records Assistant", layout="wide")
    st.title("Academic Records Assistant")
    st.caption("Multi-agent natural-language querying of academic records — "
               "Hifza Malook (BCSF24M038), Hareem Fatima (BCSF24M045)")

    with st.sidebar:
        user_label = st.selectbox("Logged in as", list(USERS))
        version_label = st.selectbox("Agent version", list(VERSIONS))
        left = llm.remaining_today()
        st.metric("Free-tier tokens left today", f"{left:,}")
        st.caption(f"Model: `{llm.MODEL}` via OmniRoute")
        if st.button("Clear conversation"):
            st.session_state.history = []
        st.markdown("**Try asking:**")
        for q in EXAMPLES:
            st.caption(f"• {q}")

    role, user_id = USERS[user_label]
    version = VERSIONS[version_label]
    st.session_state.setdefault("history", [])

    for item in st.session_state.history:
        with st.chat_message("user"):
            st.write(item["question"])
            st.caption(f"{item['user']} · {item['version']}")
        with st.chat_message("assistant"):
            show_result(item["out"]) if "out" in item else st.error(item["error"])

    question = st.chat_input("Ask about grades, attendance, fees, courses...")
    if not question:
        return
    with st.chat_message("user"):
        st.write(question)
        st.caption(f"{user_label} · {version_label}")
    item = {"question": question, "user": user_label, "version": version_label}
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                item["out"] = ask(version, question, role, user_id)
                show_result(item["out"])
            except llm.BudgetExceeded as exc:
                item["error"] = f"Today's free-tier budget is used up. {exc}"
                st.error(item["error"])
            except Exception as exc:  # keep the demo alive whatever happens
                item["error"] = f"Something went wrong: {exc}"
                st.error(item["error"])
    st.session_state.history.append(item)


main()

"""
Streamlit demo: sign in as a student, teacher or administrator, ask the
academic records system a question in plain English, and see how the agents
reached the answer.

Run (with the database and OmniRoute running):
    streamlit run demo/app.py

Sign-in
    The username is checked against the app_users table, which links each
    login to its role and to a student or teacher record. The schema has no
    password column (it was frozen before the build), so the demo uses one
    shared demo password, DEMO_PASSWORD below. A real deployment would put the
    university's single sign-on in front of this. What matters for access
    control is what happens after sign-in: the app passes only the signed-in
    user_id to the agent, V5's guard looks up the role from app_users, and
    PostgreSQL row-level security filters every query by that identity. Nothing
    typed into the question can change it.

Every question makes real model calls against the free-tier budget, so the
remaining budget is shown and a question that would exceed it is refused.

UI tests (no model calls): python demo/test_ui.py
"""

from __future__ import annotations

import asyncio
import html
import importlib
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import llm, memory  # noqa: E402

DSN = os.environ.get("DATABASE_URL", "postgresql://academic:academic@localhost:5433/academic")
DEMO_PASSWORD = "demo123"

# Accounts offered for one-click sign-in. Any other app_users username also
# works from the form.
DEMO_ACCOUNTS = [
    ("student043", "Her own courses, marks, attendance and fees"),
    ("student028", "Her own records; she still owes fees"),
    ("teacher003", "Students in the four sections she teaches"),
    ("admin1", "Every record in the university"),
]

VERSIONS = {
    "V5: full system with access control": "v5",
    "V4: adds the router": "v4",
    "V3: adds the critic and retries": "v3",
    "V2: adds solved examples": "v2",
    "V1: adds schema linking": "v1",
    "V0: baseline, one call": "v0",
}

# Pipeline steps: (label, made by the AI model?, first version that has it)
PIPELINE = [
    ("Guard", False, 5),
    ("Router", True, 4),
    ("Schema linking", False, 1),
    ("Examples", False, 2),
    ("SQL writer", True, 0),
    ("Read-only query", False, 0),
    ("Critic", True, 3),
]

EXAMPLES = {
    "student": ["Which courses am I taking this semester?", "What is my CGPA?",
                "How much do I still owe in fees?", "Which students are struggling?",
                "What is Crystal Robinson's CGPA?", "Please enrol me in CS-402 for next semester."],
    "teacher": ["Which sections am I teaching this semester?",
                "Which of my students have attendance below 75 percent this semester?",
                "What is the average mark in each of my sections?",
                "How much does Crystal Robinson still owe in fees?",
                "Which students are struggling?", "What's the weather like today?"],
    "admin": ["How many teachers do we have?",
              "Which students are on academic probation in the latest semester?",
              "What is the average CGPA on each degree programme?",
              "What is the total amount of fees still outstanding university-wide?",
              "Which students are struggling?", "Delete all attendance records for CS-301."],
}

# How many of each role's examples are ordinary record questions; the rest show
# SQLina asking back or refusing.
EXAMPLE_SPLIT = {"student": 3, "teacher": 3, "admin": 4}

ROLE_COLOR = {"student": "#0f766e", "teacher": "#5b4bc4", "admin": "#b45309"}
ROLE_NAME = {"student": "Student", "teacher": "Teacher", "admin": "Administrator"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root { --ink:#0f1b2d; --teal:#0f766e; --bright:#5eead4; --amber:#b45309; --slate:#5b6876;
        --rule:#dfe3e8; --page:#f7f8fa; }
html, body, .stApp, .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: var(--page); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display: none !important; }
.block-container { padding-top: 2.5rem; max-width: 1080px; }
code, pre { font-family: 'JetBrains Mono', monospace !important; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--ink); letter-spacing: -0.01em; }
*:focus-visible { outline: 2px solid var(--teal) !important; outline-offset: 2px; }

/* sidebar: the one dark surface, like the deck */
[data-testid="stSidebar"] { background: var(--ink); }
[data-testid="stSidebar"] * { color: #c9d4e0; }
[data-testid="stSidebar"] label p { color: #8fa3b8 !important; font-size: .85rem !important; font-weight: 500; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div > div { background: #ffffff !important; border-radius: 6px; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] input { color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important; font-weight: 500; }
[data-testid="stSidebar"] code { background: #1d3049 !important; color: var(--bright) !important; padding: 1px 5px; border-radius: 4px; }
[data-testid="stSidebar"] .stButton button { width: 100%; background: transparent; color: #c9d4e0;
  border: 1px solid #34506e; border-radius: 6px; }
[data-testid="stSidebar"] .stButton button:hover { border-color: var(--bright); color: var(--bright); }
.side-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 22px; }
.side-brand span { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 1.3rem; font-weight: 700;
  color: #fff !important; letter-spacing: -0.01em; }
.side-brand span em { font-style: normal; color: var(--bright) !important; }
.mem-badge { display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border-radius: 999px;
  background: #12343a; border: 1px solid #1f5b58; font-size: .82rem; font-weight: 600; color: var(--bright) !important;
  cursor: help; }
.notes-h { margin-top: 14px; font-size: .82rem; font-weight: 600; color: #cfe0ef !important; }
.notes { margin: 6px 0 4px 0; padding-left: 18px; }
.notes li { font-size: .82rem; color: #cfe0ef !important; margin-bottom: 4px; line-height: 1.35; }
.notes li.none { list-style: none; margin-left: -18px; color: #8fa3b8 !important; }
.mem-badge i { width: 8px; height: 8px; border-radius: 50%; background: var(--bright); display: inline-block; }
.id-name { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 1.35rem; font-weight: 600; color: #fff !important; line-height: 1.2; }
.id-line { font-size: .85rem; color: #8fa3b8 !important; margin-top: 4px; }
.id-line code { font-size: .8rem; }
.id-role { display: inline-block; margin-top: 10px; padding: 2px 9px; border-radius: 4px; font-size: .8rem;
  font-weight: 600; color: #fff !important; }
.id-rule { border: none; border-top: 1px solid #253a55; margin: 18px 0; }
.budget { font-size: .85rem; color: #8fa3b8 !important; display: flex; justify-content: space-between; }
.budget b { color: #fff !important; font-weight: 600; }
.bar { height: 4px; background: #253a55; margin-top: 6px; }
.bar > div { height: 100%; background: var(--bright); }
.side-small { font-size: .78rem; color: #6f859c !important; margin-top: 8px; line-height: 1.5; }

/* page heading */
.page-h { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 2rem; font-weight: 600; color: var(--ink); margin: 0; }
.page-sub { color: var(--slate); margin: 6px 0 22px; max-width: 62ch; line-height: 1.55; }

/* pipeline: a real sequence, so it reads as one */
.pipe { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 4px; margin: 0 0 8px; max-width: 100%; }
.pipe .s { padding: 7px 12px; font-size: .82rem; color: #a3adb8; background: #f0f2f5;
  border: 1px dashed #d3d9e0; border-radius: 999px; white-space: nowrap; }
.pipe .s.on { color: var(--ink); font-weight: 500; background: #fff; border: 1px solid var(--rule); }
.pipe .s.on.ai { background: #e6f2f0; color: var(--teal); font-weight: 600; border-color: #9fd6cd; }
.pipe .arr { color: #a3adb8; font-size: .85rem; padding: 0 1px; }
.pipe-note { font-size: .8rem; color: var(--slate); margin-bottom: 26px; }
.pipe-note i { font-style: normal; color: var(--teal); font-weight: 600; }

/* suggested questions: a plain list */
.list-h { font-size: .95rem; font-weight: 600; color: var(--ink); margin: 0 0 2px; }
.list-sub { font-size: .82rem; color: var(--slate); margin: 0 0 10px; }
.st-key-examples .stButton button, .st-key-examples_edge .stButton button { width: 100%; justify-content: flex-start;
  text-align: left; background: #fff; border: 1px solid var(--rule); border-left: 4px solid var(--teal);
  border-radius: 8px; padding: 12px 14px; color: var(--ink); font-size: .95rem; font-weight: 500; min-height: 54px; }
.st-key-examples_edge .stButton button { border-left-color: var(--amber); }
.st-key-examples .stButton button:hover { border-color: var(--teal); color: var(--teal); background: #f4fbfa; }
.st-key-examples_edge .stButton button:hover { border-color: var(--amber); color: var(--amber); background: #fdf7f0; }
.st-key-examples_edge { margin-bottom: 8px; }

.st-key-examples button div, .st-key-examples_edge button div, .st-key-accounts button div { justify-content: flex-start !important;
  text-align: left !important; width: 100%; }
.st-key-examples button p, .st-key-examples_edge button p, .st-key-accounts button p { text-align: left !important; }
.st-key-accounts button p { line-height: 1.5; }

/* the record sheet: the one emphasised thing */
[data-testid="stChatMessage"] { background: transparent; padding: 6px 0; }
.asked { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 1.25rem; font-weight: 600; color: var(--ink); }
.asked-meta { font-size: .8rem; color: var(--slate); margin-top: 2px; }
[class*="st-key-sheet-"] { background: #fff; border: 1px solid var(--rule); border-left: 4px solid var(--teal);
  border-radius: 4px; padding: 16px 20px 14px; gap: .75rem; }
[class*="st-key-sheet-clarify"] { border-left-color: #3b4cca; }
[class*="st-key-sheet-refuse"] { border-left-color: var(--amber); }
[class*="st-key-sheet-error"] { border-left-color: #b42318; }
.verdict { font-weight: 600; font-size: .92rem; color: var(--teal); line-height: 1.5; padding-bottom: 2px; }
.verdict.clarify { color: #3b4cca; }
.verdict.refuse { color: var(--amber); }
.verdict.error { color: #b42318; }
.reply { font-size: 1.02rem; color: var(--ink); line-height: 1.6; margin-top: 6px; max-width: 72ch; }
.facts { display: grid; grid-template-columns: max-content 1fr; gap: 2px 18px; font-size: .86rem;
  margin: 2px 0 10px; color: var(--slate); }
.facts dt, .facts dd { line-height: 1.6; }
.facts dd { margin: 0; color: var(--ink); }
[data-testid="stExpander"] { border: none !important; border-top: 1px solid var(--rule) !important;
  border-radius: 0 !important; background: transparent; }
[data-testid="stExpander"] summary p { font-size: .88rem; font-weight: 500; color: var(--ink); }
[data-testid="stChatInput"] { border-radius: 8px; }
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
  background: var(--page) !important; }

/* sign-in */
.brand { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 2.4rem; font-weight: 700; color: var(--ink);
  line-height: 1.05; margin: 8px 0 12px; }
.lede { color: var(--slate); font-size: 1.02rem; line-height: 1.6; max-width: 46ch; }
.roles { margin-top: 26px; border-top: 1px solid var(--rule); }
.role-row { display: grid; grid-template-columns: 120px 1fr; gap: 12px; padding: 12px 0;
  border-bottom: 1px solid var(--rule); font-size: .92rem; }
.role-row b { color: var(--ink); }
.role-row span { color: var(--slate); }
.promise { margin-top: 18px; padding: 12px 16px; border-left: 4px solid var(--teal); background: #e6f2f0;
  border-radius: 0 8px 8px 0; font-size: .95rem; line-height: 1.5; color: var(--ink); max-width: 46ch; }
.promise b { color: var(--teal); }
.note { font-size: .85rem; color: var(--slate); margin-top: 14px; line-height: 1.55; }
[data-testid="stForm"] { background: #fff; border: 1px solid var(--rule); border-radius: 8px; padding: 20px 22px; }
[data-testid="stFormSubmitButton"] button { background: var(--teal) !important; color: #fff !important;
  border: none !important; border-radius: 6px !important; width: 100%; font-weight: 600 !important; }
[data-testid="stFormSubmitButton"] button:hover { background: #0b5f59 !important; }
.st-key-accounts .stButton button { width: 100%; justify-content: flex-start; text-align: left; background: transparent;
  border: none; border-bottom: 1px solid var(--rule); border-radius: 0; padding: 10px 2px; color: var(--ink); }
.st-key-accounts .stButton button:hover { color: var(--teal); background: transparent; }
.acct-h { font-size: .95rem; font-weight: 600; margin: 26px 0 2px; color: var(--ink); }

@media (max-width: 640px) {
  .brand { font-size: 1.9rem; }
  .page-h { font-size: 1.6rem; }
  .pipe .s { padding: 5px 8px; font-size: .74rem; }
  .pipe .arr { font-size: .74rem; }
}
</style>
"""


# ---------------------------------------------------------------- data access

def lookup_user(username: str) -> dict | None:
    """Resolve a username to the account the agent will run as. This is the
    app's sign-in step; it is not part of the agent and makes no model call."""
    sql = """
        SELECT u.user_id, u.username, u.role, u.student_id, u.teacher_id,
               COALESCE(s.name, t.name, 'Administrator') AS name,
               s.roll_no, p.title AS programme, t.designation, d.name AS dept
        FROM app_users u
        LEFT JOIN students s   ON s.student_id = u.student_id
        LEFT JOIN teachers t   ON t.teacher_id = u.teacher_id
        LEFT JOIN programmes p ON p.programme_id = s.programme_id
        LEFT JOIN departments d ON d.dept_id = COALESCE(t.dept_id, p.dept_id)
        WHERE u.username = %s"""
    with psycopg.connect(DSN) as conn:
        row = conn.execute(sql, (username.strip(),)).fetchone()
    if not row:
        return None
    keys = ["user_id", "username", "role", "student_id", "teacher_id", "name",
            "roll_no", "programme", "designation", "dept"]
    return dict(zip(keys, row))


def describe(u: dict) -> str:
    if u["role"] == "student":
        return f"<code>{u['roll_no']}</code>, {html.escape(u['programme'])}"
    if u["role"] == "teacher":
        return f"{html.escape(u['designation'])}, {html.escape(u['dept'])}"
    return "Full access to all records"


# ------------------------------------------------------------------- agents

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
    if version == "v5":
        # V5 keeps this user's conversation (agent/memory.py): follow-ups work,
        # and the memory survives restarts. The other versions stay stateless.
        return asyncio.run(module.answer(question, role, user_id, remember_chat=True))
    return asyncio.run(module.answer(question, role, user_id))


def remembered(user_id: int) -> int:
    try:
        return len(asyncio.run(memory.recall(user_id)))
    except Exception:
        return 0


def saved_notes(user_id: int) -> list[str]:
    try:
        return asyncio.run(memory.notes(user_id))
    except Exception:
        return []


def forget_notes(user_id: int) -> None:
    try:
        asyncio.run(memory.forget_notes(user_id))
    except Exception:
        pass


def forget(user_id: int) -> None:
    try:
        asyncio.run(memory.forget(user_id))
    except Exception:
        pass


# ----------------------------------------------------------------- rendering

def pipeline_html(version: str) -> str:
    n = int(version[1])
    cells = '<div class="arr" aria-hidden="true">→</div>'.join(
        f'<div class="s {"on" if n >= since else ""} '
        # V4 and V5 use the database as the critic (no model call); only V3 asks a model
        f'{"ai" if ai and not (label == "Critic" and n >= 4) else ""}">{label}</div>'
        for label, ai, since in PIPELINE)
    return (f'<div class="pipe" data-version="{version}">{cells}</div>'
            '<div class="pipe-note">Steps in <i>teal</i> are made by the AI model; the rest are '
            'plain code. Greyed steps are not in this version.</div>')


def show_result(out: dict, n: int) -> None:
    action = out.get("action")
    kind, verdict = {"clarify": ("clarify", "Needs one more detail"),
                     "refuse": ("refuse", "Refused")}.get(action, ("answer", "Answered from the database"))
    df = rows_to_frame(out.get("answer", "")) if kind == "answer" and out.get("sql") else None

    facts = []
    if out.get("route") == "note":
        facts.append(("Long-term memory", "saved as a note, no model call"))
    elif out.get("route"):
        facts.append(("Router decision", out["route"]))
    if out.get("scope"):
        s = out["scope"]
        who = ROLE_NAME[s["role"]]
        if s.get("student_id"):
            who += f", student {s['student_id']}"
        if s.get("teacher_id"):
            who += f", teacher {s['teacher_id']}"
        facts.append(("Runs as", f"{who} (from sign-in, not the question)"))
    if out.get("tables"):
        facts.append(("Tables used", f"{len(out['tables'])} of 28"))
    if out.get("attempts"):
        facts.append(("Queries written", str(out["attempts"])))
    if out.get("fell_back"):
        facts.append(("Note", "the last working query was used after retries ran out"))
    facts_html = ('<dl class="facts">' + "".join(
        f"<dt>{k}</dt><dd>{html.escape(v)}</dd>" for k, v in facts) + "</dl>") if facts else ""

    with st.container(key=f"sheet-{kind}-{n}"):
        st.markdown(f'<div class="verdict {kind}">{verdict}</div>', unsafe_allow_html=True)
        if df is not None:
            st.dataframe(df, use_container_width=True, hide_index=True)
            if df.attrs.get("more"):
                st.caption(df.attrs["more"])
        else:
            st.markdown(f'<div class="reply">{html.escape(out.get("answer", ""))}</div>',
                        unsafe_allow_html=True)
        if facts_html:
            st.markdown(facts_html, unsafe_allow_html=True)

    if out.get("sql"):
        with st.expander("SQL that produced this answer"):
            st.code(out["sql"], language="sql")
    if out.get("trace"):
        with st.expander(f"Critic loop: {len(out['trace'])} review(s)"):
            for e in out["trace"]:
                verdict = "approved" if e["verdict"] == "approve" else "sent back"
                judge = "the database" if e["critic"] == "database" else "the critic model"
                st.markdown(f"**Attempt {e['attempt']}** was {verdict} by {judge}.")
                st.code(e["sql"], language="sql")
                if e.get("feedback"):
                    st.caption(e["feedback"])
    if out.get("tables"):
        with st.expander(f"Tables chosen by schema linking ({len(out['tables'])})"):
            st.write(", ".join(out["tables"]))
    if out.get("examples"):
        with st.expander("Solved examples shown to the model"):
            st.write(", ".join(out["examples"]))


# ------------------------------------------------------------------- screens

def sign_in(username: str, password: str) -> None:
    if not username.strip():
        st.session_state.login_error = "Enter a username, for example student043."
        return
    user = lookup_user(username)
    if user is None or password != DEMO_PASSWORD:
        st.session_state.login_error = ("That username and password don't match. "
                                        f"Every demo account uses the password {DEMO_PASSWORD}.")
        return
    st.session_state.user = user
    st.session_state.history = []
    st.session_state.pop("login_error", None)


def logo_svg(size: int) -> str:
    """The project mark: a chat bubble (the question) holding table rows (the records)."""
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" role="img" '
            'aria-label="SQLina logo" style="display:block;">'
            '<rect width="64" height="64" rx="16" fill="#5eead4"/>'
            '<path d="M16 10H48a8 8 0 0 1 8 8V36a8 8 0 0 1-8 8H34L24 54V44H16a8 8 0 0 1-8-8V18a8 8 0 0 1 8-8Z" fill="#0f1b2d"/>'
            '<rect x="17" y="19" width="30" height="4" rx="2" fill="#5eead4"/>'
            '<rect x="17" y="27" width="22" height="4" rx="2" fill="#f2b46b"/>'
            '<rect x="17" y="35" width="26" height="4" rx="2" fill="#5eead4"/></svg>')


def login_screen() -> None:
    left, gap, right = st.columns([1.15, 0.12, 1])
    with left:
        st.markdown(f"""
          {logo_svg(72)}
          <div class="brand">SQLina</div>
          <div class="lede">Your academic records assistant. Ask about courses, marks, attendance and fees in plain English.
          You only ever see the records your account is allowed to see.</div>
          <div class="promise"><b>SQLina writes the SQL. The database decides what you can see.</b>
          Every query runs as your account, so a trick question cannot reach anyone else's records.</div>
          <div class="roles">
            <div class="role-row"><b>Student</b><span>Their own courses, marks, attendance, results and fees</span></div>
            <div class="role-row"><b>Teacher</b><span>Students in the sections they teach; no fee records</span></div>
            <div class="role-row"><b>Administrator</b><span>Every record in the university</span></div>
          </div>
          <div class="note">The demo accounts below are real accounts in the database.
          They all use the password <code>{DEMO_PASSWORD}</code>.</div>""", unsafe_allow_html=True)

    with right:
        with st.form("login", clear_on_submit=False):
            st.markdown("### Sign in")
            username = st.text_input("Username", placeholder="student043")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", use_container_width=True):
                sign_in(username, password)
                if "user" in st.session_state:
                    st.rerun()
        if st.session_state.get("login_error"):
            st.error(st.session_state.login_error)

        st.markdown('<div class="acct-h">Or use a demo account</div>', unsafe_allow_html=True)
        with st.container(key="accounts"):
            for uname, blurb in DEMO_ACCOUNTS:
                u = lookup_user(uname)
                if u is None:
                    continue
                label = f"**{u['name']}**, {ROLE_NAME[u['role']].lower()}, signs in as `{uname}`  \n{blurb}"
                if st.button(label, key=f"acct_{uname}", use_container_width=True):
                    sign_in(uname, DEMO_PASSWORD)
                    st.rerun()


def sidebar(user: dict) -> str:
    with st.sidebar:
        color = ROLE_COLOR[user["role"]]
        st.markdown(f"""
          <div class="side-brand">{logo_svg(36)}<span>SQL<em>ina</em></span></div>
          <div class="id-name">{html.escape(user['name'])}</div>
          <div class="id-line">{describe(user)}</div>
          <div class="id-line">Signed in as <code>{html.escape(user['username'])}</code></div>
          <span class="id-role" style="background:{color};">{ROLE_NAME[user['role']]}</span>
          <hr class="id-rule">""", unsafe_allow_html=True)

        version_label = st.selectbox("Agent version", list(VERSIONS))
        left = llm.remaining_today()
        pct = max(0, min(100, round(100 * left / llm.DAILY_TOKEN_BUDGET)))
        fallback_text = (f", falls back to <code>{html.escape(llm.FALLBACK_MODEL)}</code>"
                         if llm.FALLBACK_MODEL else "")
        st.markdown(f"""
          <hr class="id-rule">
          <div class="budget"><span>Free tokens left today</span><b>{left:,}</b></div>
          <div class="bar"><div style="width:{pct}%;"></div></div>
          <div class="side-small">Model <code>{html.escape(llm.MODEL)}</code> via OmniRoute{fallback_text}.
          A question uses about 3,000 tokens.</div>
          <hr class="id-rule">""", unsafe_allow_html=True)

        if VERSIONS[version_label] == "v5":
            n = remembered(user["user_id"])
            tip = (f"SQLina remembers your last {memory.KEEP_TURNS} questions, so you can ask a "
                   "follow-up such as 'and the semester before?'. Kept per user; survives a restart.")
            st.markdown(f"""
              <span class="mem-badge" title="{tip}"><i></i>Memory on · {n} saved</span>
              <div class="side-small">Follow-up questions work.</div>""", unsafe_allow_html=True)
            notes = saved_notes(user["user_id"])
            items = "".join(f"<li>{html.escape(t)}</li>" for t in notes) or \
                "<li class='none'>None yet. Type <i>Remember: ...</i>, or answer one of SQLina's questions.</li>"
            st.markdown(f"""
              <div class="notes-h">Long-term notes · {len(notes)}</div>
              <ul class="notes">{items}</ul>
              <div class="side-small">Kept across chats, even after Clear chat.</div>""",
                        unsafe_allow_html=True)
            if notes and st.button("Forget notes", key="forget_notes"):
                forget_notes(user["user_id"])
                st.rerun()
            st.markdown('<hr class="id-rule">', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        if c1.button("Clear chat"):
            st.session_state.history = []
            forget(user["user_id"])
        if c2.button("Sign out"):
            for k in ("user", "history", "pending"):
                st.session_state.pop(k, None)
            st.rerun()
    return VERSIONS[version_label]


def render_question(question: str, vlabel: str) -> None:
    st.markdown(f'<div class="asked">{html.escape(question)}</div>'
                f'<div class="asked-meta">Asked with {html.escape(vlabel)}</div>', unsafe_allow_html=True)


def chat_screen(user: dict) -> None:
    version = sidebar(user)
    st.markdown('<h1 class="page-h">Ask SQLina about your records</h1>'
                '<p class="page-sub">Type a question in plain English. You get the answer as a table, '
                'with the SQL query that produced it so anyone can check it.</p>', unsafe_allow_html=True)
    st.markdown(pipeline_html(version), unsafe_allow_html=True)

    st.session_state.setdefault("history", [])
    if not st.session_state.history:
        qs = EXAMPLES[user["role"]]
        cut = EXAMPLE_SPLIT[user["role"]]
        groups = [("examples", "Your records", "Questions SQLina answers from the database.", qs[:cut], 0),
                  ("examples_edge", "Watch it refuse or ask back",
                   "Unclear, off-topic or not allowed: SQLina asks a question back or refuses.", qs[cut:], cut)]
        for key, title, sub, items, start in groups:
            st.markdown(f'<div class="list-h">{title}</div><div class="list-sub">{sub}</div>',
                        unsafe_allow_html=True)
            with st.container(key=key):
                cols = st.columns(2)
                for j, q in enumerate(items):
                    if cols[j % 2].button(q, key=f"ex_{start + j}", use_container_width=True):
                        st.session_state.pending = q
                        st.rerun()

    for n, item in enumerate(st.session_state.history):
        with st.chat_message("user", avatar=":material/person:"):
            render_question(item["question"], item["version"])
        with st.chat_message("assistant", avatar=":material/table_view:"):
            if "out" in item:
                show_result(item["out"], n)
            else:
                with st.container(key=f"sheet-error-{n}"):
                    st.markdown(f'<div class="verdict error">Could not answer</div><div class="reply">'
                                f'{html.escape(item["error"])}</div>', unsafe_allow_html=True)

    typed = st.chat_input("Ask about grades, attendance, fees or courses")
    question = typed or st.session_state.pop("pending", None)
    if not question:
        return
    vlabel = next(k for k, v in VERSIONS.items() if v == version)
    with st.chat_message("user", avatar=":material/person:"):
        render_question(question, vlabel)
    item = {"question": question, "version": vlabel}
    with st.chat_message("assistant", avatar=":material/table_view:"):
        with st.spinner("Finding the answer..."):
            try:
                item["out"] = ask(version, question, user["role"], user["user_id"])
            except llm.BudgetExceeded as exc:
                item["error"] = f"Today's free-tier budget is used up. It resets tomorrow. {exc}"
            except Exception as exc:  # keep the demo alive whatever happens
                item["error"] = f"The system hit an error: {exc}"
    st.session_state.history.append(item)
    st.rerun()


_ICON_FILE = Path(__file__).resolve().parent.parent / "docs" / "assets" / "logo-128.png"
ICON = str(_ICON_FILE) if _ICON_FILE.exists() else ":material/school:"


def main() -> None:
    st.set_page_config(page_title="SQLina: Academic Records Assistant", page_icon=ICON,
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if "user" not in st.session_state:
        login_screen()
    else:
        chat_screen(st.session_state.user)


main()

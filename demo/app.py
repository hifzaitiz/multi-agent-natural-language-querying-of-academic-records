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
import threading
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


ROLE_COLOR = {"student": "#0f766e", "teacher": "#5b4bc4", "admin": "#b45309"}
ROLE_NAME = {"student": "Student", "teacher": "Teacher", "admin": "Administrator"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root { --ink:#0f1b2d; --ink2:#152740; --ink3:#1d3352; --teal:#0f766e; --bright:#5eead4; --amber:#b45309;
        --gold:#f2b46b; --slate:#5b6876; --rule:#e3e8ef; --page:#f4f6f9; --card:#ffffff;
        --lift: 0 1px 2px rgba(15,27,45,.05), 0 10px 30px -12px rgba(15,27,45,.16); }
html, body, .stApp, .stApp p, .stApp div, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp li,
.stApp td, .stApp th, .stApp dt, .stApp dd { font-family: 'Inter', system-ui, sans-serif !important; }
.stApp .brand, .stApp .wordmark span, .stApp .side-brand span, .stApp .signin-h, .stApp .page-h, .stApp .list-h,
.stApp .asked, .stApp .id-name, .stApp .budget b, .stApp .trust b, .stApp h1, .stApp h2, .stApp h3 {
  font-family: 'Space Grotesk', 'Segoe UI', sans-serif !important; }
.stApp code, .stApp pre, .stApp pre *, .stApp .sp-sql, .stApp .sp-sql *, .stApp .sp-rows td.n {
  font-family: 'JetBrains Mono', monospace !important; }
.stApp { background: var(--page); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display: none !important; }
.block-container { padding-top: 2rem; max-width: 1120px; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--ink); letter-spacing: -0.02em; }
*:focus-visible { outline: 2px solid var(--teal) !important; outline-offset: 2px; }

/* ---------------------------------------------------------------- sign-in */
.st-key-signin [data-testid="stColumn"]:first-child > div {
  background: var(--ink); border-radius: 28px; padding: 40px 40px 34px; position: relative; overflow: hidden; }
.st-key-signin [data-testid="stColumn"]:first-child > div::after {
  content: ""; position: absolute; right: -120px; top: -120px; width: 340px; height: 340px; border-radius: 50%;
  border: 1px solid #22405f; box-shadow: 0 0 0 40px rgba(94,234,212,.03), 0 0 0 80px rgba(94,234,212,.02);
  pointer-events: none; }
.hero-panel { position: relative; z-index: 1; }
.wordmark { display: flex; align-items: center; gap: 12px; }
.wordmark span { font-family: 'Space Grotesk', sans-serif; font-size: 1.45rem; font-weight: 700; color: #fff;
  letter-spacing: -0.01em; }
.brand { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 3.1rem; font-weight: 600; color: #fff;
  line-height: 1.04; letter-spacing: -0.035em; margin: 34px 0 16px; max-width: 13ch; }
.lede { color: #b4c3d4; font-size: 1.04rem; line-height: 1.65; max-width: 46ch; }

/* the specimen: one real question, the SQL SQLina wrote, the rows it got back */
.specimen { margin-top: 30px; background: var(--ink2); border: 1px solid #24405e; border-radius: 18px; overflow: hidden; }
.sp-q { display: flex; gap: 12px; align-items: flex-start; padding: 16px 18px; color: #fff; font-size: .98rem;
  line-height: 1.5; border-bottom: 1px solid #22395a; }
.sp-q i { flex: none; width: 28px; height: 28px; border-radius: 50%; background: #2a4466; color: #cfe0ef;
  font-style: normal; font-size: .72rem; font-weight: 600; display: grid; place-items: center; }
.sp-sql { margin: 0; padding: 14px 18px; background: transparent; font-family: 'JetBrains Mono', monospace; font-size: .8rem; line-height: 1.7;
  color: #9fb3c8; white-space: pre-wrap; word-break: break-word; border-bottom: 1px solid #22395a; }
.sp-sql b { color: var(--bright); font-weight: 500; }
.stApp .sp-rows { width: 100%; border-collapse: collapse; font-size: .86rem; border: none !important; margin: 0; }
.stApp .sp-rows td { padding: 9px 18px; color: #dbe6f1; border: none !important; border-bottom: 1px solid #1d3352 !important;
  background: transparent; }
.sp-rows tr:last-child td { border-bottom: none; }
.sp-rows td.n { text-align: right; font-family: 'JetBrains Mono', monospace; color: var(--bright); }
.sp-foot { padding: 10px 18px; font-size: .78rem; color: #7f95ad; background: #132338; }

.trust { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 28px; }
.trust div { border-top: 1px solid #2a4466; padding-top: 12px; }
.trust b { display: block; color: #fff; font-family: 'Space Grotesk', sans-serif; font-size: 1rem; font-weight: 600; }
.trust span { display: block; color: #8fa3b8; font-size: .84rem; line-height: 1.5; margin-top: 4px; }

.signin-h { font-family: 'Space Grotesk', sans-serif; font-size: 1.9rem; font-weight: 600; color: var(--ink);
  letter-spacing: -0.02em; margin: 26px 0 4px; }
.signin-sub { color: var(--slate); font-size: .95rem; margin-bottom: 18px; }
[data-testid="stForm"] { background: var(--card); border: 1px solid var(--rule); border-radius: 20px; padding: 22px 24px 18px;
  box-shadow: var(--lift); }
[data-testid="stForm"] input { border-radius: 10px !important; }
[data-testid="stForm"] [data-baseweb="input"] { border-radius: 10px !important; background: #f8fafc; }
[data-testid="stFormSubmitButton"] button { background: var(--ink) !important; color: #fff !important; min-height: 46px;
  border: none !important; border-radius: 12px !important; width: 100%; font-weight: 600 !important; }
[data-testid="stFormSubmitButton"] button:hover { background: var(--teal) !important; }
.acct-h { font-size: .95rem; font-weight: 600; margin: 28px 0 10px; color: var(--ink); }
.st-key-accounts { gap: 10px; }
.st-key-accounts .stButton button { width: 100%; justify-content: flex-start; text-align: left; background: var(--card);
  border: 1px solid var(--rule); border-radius: 14px; padding: 12px 16px 12px 64px; color: var(--ink); min-height: 66px;
  position: relative; transition: border-color .15s, box-shadow .15s; }
.st-key-accounts .stButton button::before { content: var(--initials); position: absolute; left: 14px; top: 50%;
  transform: translateY(-50%); width: 36px; height: 36px; border-radius: 50%; background: var(--role);
  color: #fff; font-size: .78rem; font-weight: 600; display: grid; place-items: center; letter-spacing: .02em; }
.st-key-accounts .stButton button:hover { border-color: var(--role); box-shadow: var(--lift); color: var(--ink); background: var(--card); }
.st-key-accounts button p { line-height: 1.45; font-size: .9rem; color: var(--slate); }
.st-key-accounts button p strong { color: var(--ink); font-size: .98rem; }
.note { font-size: .84rem; color: var(--slate); margin-top: 16px; line-height: 1.55; }

/* ---------------------------------------------------------------- sidebar */
[data-testid="stSidebar"] { background: var(--ink); border-right: 1px solid #1d3352; }
[data-testid="stSidebar"] * { color: #c9d4e0; }
[data-testid="stSidebar"] label p { color: #8fa3b8 !important; font-size: .82rem !important; font-weight: 500; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div > div { background: #ffffff !important; border-radius: 10px; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] input { color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important; font-weight: 500; }
[data-testid="stSidebar"] code { background: #1d3049 !important; color: var(--bright) !important; padding: 1px 6px; border-radius: 5px; }
[data-testid="stSidebar"] .stButton button { width: 100%; background: transparent; color: #c9d4e0;
  border: 1px solid #2f4a6b; border-radius: 10px; }
[data-testid="stSidebar"] .stButton button:hover { border-color: var(--bright); color: var(--bright); }
.side-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 26px; }
.side-brand span { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 1.3rem; font-weight: 700;
  color: #fff !important; letter-spacing: -0.01em; }
.who { background: var(--ink2); border: 1px solid #22395a; border-radius: 16px; padding: 14px 16px; }
.who-top { display: flex; gap: 12px; align-items: center; margin-bottom: 10px; }
.who .av { flex: none; width: 44px; height: 44px; border-radius: 50%; display: grid; place-items: center;
  font-weight: 600; font-size: .9rem; color: #fff !important; }
.id-name { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 1.12rem; font-weight: 600; color: #fff !important; line-height: 1.2; }
.id-line { font-size: .8rem; color: #8fa3b8 !important; margin-top: 3px; line-height: 1.4; }
.id-line code { font-size: .76rem; }
.id-role { display: inline-block; margin-top: 4px; padding: 1px 9px; border-radius: 999px; font-size: .74rem;
  font-weight: 600; color: #fff !important; }
.id-rule { border: none; border-top: 1px solid #1f3654; margin: 20px 0; }
.budget { font-size: .82rem; color: #8fa3b8 !important; }
.budget b { display: block; font-family: 'Space Grotesk', sans-serif; font-size: 1.7rem; font-weight: 600; color: #fff !important;
  letter-spacing: -0.02em; margin-top: 2px; }
.bar { height: 6px; background: #1d3352; margin-top: 10px; border-radius: 999px; overflow: hidden; }
.bar > div { height: 100%; background: var(--bright); border-radius: 999px; }
.side-small { font-size: .78rem; color: #6f859c !important; margin-top: 8px; line-height: 1.5; }
.mem-badge { display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border-radius: 999px;
  background: #12343a; border: 1px solid #1f5b58; font-size: .8rem; font-weight: 600; color: var(--bright) !important; cursor: help; }
.mem-badge i { width: 8px; height: 8px; border-radius: 50%; background: var(--bright); display: inline-block; }
.notes-h { margin-top: 16px; font-size: .82rem; font-weight: 600; color: #cfe0ef !important; }
.notes { margin: 8px 0 4px 0; padding: 0; list-style: none; }
.notes li { font-size: .8rem; color: #cfe0ef !important; margin-bottom: 6px; line-height: 1.4; padding: 8px 10px;
  background: var(--ink2); border: 1px solid #22395a; border-radius: 10px; }
.notes li.none { background: transparent; border: 1px dashed #2a4466; color: #8fa3b8 !important; }

/* ---------------------------------------------------------------- question screen */
.banner { background: var(--ink); border-radius: 24px; padding: 30px 32px 22px; position: relative; overflow: hidden;
  margin-bottom: 18px; }
.banner::after { content: ""; position: absolute; right: -90px; bottom: -150px; width: 300px; height: 300px; border-radius: 50%;
  border: 1px solid #22405f; box-shadow: 0 0 0 36px rgba(94,234,212,.03); pointer-events: none; }
.hello { color: #8fa3b8; font-size: .92rem; margin-bottom: 6px; position: relative; }
.page-h { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 2.2rem; font-weight: 600; color: #fff !important;
  margin: 0; padding: 0 !important; letter-spacing: -0.03em; line-height: 1.1; position: relative; }
.page-sub { color: #b4c3d4; margin: 10px 0 24px; max-width: 60ch; line-height: 1.6; position: relative; }

/* pipeline: a numbered track, because it is a real sequence */
.pipe { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 0; margin: 0 0 12px; max-width: 100%;
  counter-reset: step; position: relative; z-index: 1; }
.pipe .s { counter-increment: step; display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px 6px 6px;
  font-size: .82rem; color: #5d7590; background: transparent; border: 1px dashed #2a4466; border-radius: 999px; white-space: nowrap; }
.pipe .s::before { content: counter(step); width: 20px; height: 20px; border-radius: 50%; display: grid; place-items: center;
  font-size: .7rem; font-weight: 600; background: #18304c; color: #5d7590; }
.pipe .s.on { color: #e6eef6; font-weight: 500; background: var(--ink3); border: 1px solid #34506e; }
.pipe .s.on::before { background: #2f4a6b; color: #fff; }
.pipe .s.on.ai { background: rgba(94,234,212,.1); color: var(--bright); font-weight: 600; border-color: rgba(94,234,212,.55); }
.pipe .s.on.ai::before { background: var(--bright); color: var(--ink); }
.pipe .arr { font-size: 0; width: 14px; height: 1px; background: #2f4a6b; }
.pipe-note { font-size: .8rem; color: #8fa3b8; position: relative; }
.pipe-note i { font-style: normal; color: var(--bright); font-weight: 600; }

/* suggested questions: small chips under the question box */
.try { font-size: .85rem; color: var(--slate); margin: 0 0 8px 2px; }
.st-key-examples { gap: 8px; margin-bottom: 8px; }
.st-key-examples .stButton button { background: var(--card); border: 1px solid var(--rule); border-radius: 999px;
  padding: 5px 14px; min-height: 0; color: var(--ink); font-weight: 500; }
.st-key-examples .stButton button p { font-size: .86rem; }
.st-key-examples .stButton button:hover { border-color: var(--teal); color: var(--teal); background: #f2faf9; }
.st-key-examples .stButton button:hover p { color: var(--teal); }
.st-key-accounts button div { justify-content: flex-start !important; text-align: left !important; width: 100%; }
.st-key-accounts button p { text-align: left !important; }

/* a question and its answer */
[data-testid="stChatMessage"] { background: transparent; padding: 8px 0; gap: 14px; }
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] { border-radius: 12px; }
.asked { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 1.3rem; font-weight: 600; color: var(--ink);
  letter-spacing: -0.015em; line-height: 1.3; }
.asked-meta { font-size: .8rem; color: var(--slate); margin-top: 4px; }
[class*="st-key-sheet-"] { background: var(--card); border: 1px solid var(--rule); border-radius: 18px;
  padding: 18px 22px 14px; gap: .8rem; box-shadow: var(--lift); }
.verdict { display: inline-flex; align-items: center; gap: 8px; font-weight: 600; font-size: .82rem; color: var(--teal);
  background: #e7f4f2; border-radius: 999px; padding: 4px 12px 4px 10px; line-height: 1.5; }
.verdict::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.verdict.clarify { color: #3b4cca; background: #eceefb; }
.verdict.refuse { color: var(--amber); background: #fbf1e6; }
.verdict.error { color: #b42318; background: #fdeceb; }
.reply { font-size: 1.04rem; color: var(--ink); line-height: 1.65; margin-top: 4px; max-width: 72ch; }
.facts { display: grid; grid-template-columns: max-content 1fr; gap: 6px 20px; font-size: .84rem;
  margin: 4px 0 6px; padding-top: 12px; border-top: 1px solid var(--rule); color: var(--slate); }
.facts dt, .facts dd { line-height: 1.5; }
.facts dd { margin: 0; color: var(--ink); font-weight: 500; }
.stApp .facts dt, .stApp .facts dd { font-size: .86rem; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--rule); }
[data-testid="stExpander"] { border: 1px solid var(--rule) !important; border-radius: 14px !important;
  background: var(--card); margin-top: 8px; }
[data-testid="stExpander"] summary p { font-size: .88rem; font-weight: 500; color: var(--ink); }
[data-testid="stCode"] pre { border-radius: 10px; }
[data-testid="stChatInput"] { border-radius: 16px !important; background: var(--card) !important;
  box-shadow: 0 12px 34px -14px rgba(15,27,45,.3); }
[data-testid="stChatInput"] textarea { font-size: 1rem; }
[data-testid="stChatInput"] textarea:focus, [data-testid="stChatInput"] textarea:focus-visible {
  outline: none !important; box-shadow: none !important; }
[data-testid="stChatInputSubmitButton"] { background: var(--ink) !important; border-radius: 10px !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: #fff !important; color: #fff !important; }
.st-key-askbox { margin: -4px 0 14px; }
.turn-rule { border: none; border-top: 1px solid var(--rule); margin: 26px 0 10px; }

@media (max-width: 640px) {
  .block-container { padding-top: 1rem; }
  .st-key-signin [data-testid="stColumn"]:first-child > div { padding: 26px 22px 24px; border-radius: 22px; }
  .brand { font-size: 2.15rem; margin-top: 24px; }
  .trust { grid-template-columns: 1fr; gap: 12px; }
  .banner { padding: 22px 20px 18px; border-radius: 20px; }
  .page-h { font-size: 1.6rem; }
  .pipe .s { padding: 4px 9px 4px 4px; font-size: .74rem; gap: 6px; }
  .pipe .s::before { width: 17px; height: 17px; font-size: .64rem; }
  .pipe .arr { width: 8px; }
  [class*="st-key-sheet-"] { padding: 14px 14px 10px; }
}
</style>
"""


# ---------------------------------------------------------------- data access

@st.cache_data(ttl=600, show_spinner=False)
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


def ask(version: str, question: str, role: str, user_id: int, on_step=None) -> dict:
    module = importlib.import_module(f"agent.{version}")
    if version == "v5":
        # V5 keeps this user's conversation (agent/memory.py): follow-ups work,
        # and the memory survives restarts. It also reports each step as it
        # finishes (on_step), so the screen shows the agent working.
        return asyncio.run(module.answer(question, role, user_id, remember_chat=True,
                                         on_step=on_step))
    return asyncio.run(module.answer(question, role, user_id))


# What each V5 graph step does, in the words shown on screen while it works.
STEP_TEXT = {
    "guard": "Guard: looked up who you are (tool: get_user_scope)",
    "recall": "Memory: loaded your recent turns and saved notes",
    "route": "Router (AI): decided how to handle the question",
    "short_circuit": "Router: answered without writing SQL",
    "prepare": "Prepare: picked tables and examples (tools: get_schema, get_similar_examples)",
    "write": "Writer (AI): wrote the SQL",
    "execute": "Execute: ran the SQL read-only (tool: run_readonly_query)",
    "critique": "Critic: checked the result",
    "finish": "Finish: wrote the reply",
    "remember": "Memory: saved this turn",
}


def step_line(node: str, upd: dict) -> str:
    """One line for one finished graph step, with what it decided."""
    text = STEP_TEXT.get(node, node)
    if node == "route" and upd.get("route"):
        text += f": {upd['route']}"
    elif node == "prepare" and upd.get("tables"):
        text += f": {len(upd['tables'])} of 28 tables"
    elif node == "write":
        d = upd.get("decision") or {}
        if not d.get("sql") and d.get("action"):
            text = f"Writer (AI): chose to {d['action']}"
        elif upd.get("attempt", 1) > 1:
            text += f" (attempt {upd['attempt']})"
    elif node == "execute":
        if upd.get("error"):
            text += f": error, {str(upd['error'])[:80]}"
        elif upd.get("result"):
            text += f": {upd['result'].get('row_count', 0)} row(s)"
    elif node == "critique" and upd.get("verdict"):
        text += ": approved" if upd["verdict"] == "approve" else ": sent back to the writer"
    return text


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

# Buttons use on_click callbacks: the callback runs before the page is drawn,
# so each click redraws the page once instead of twice (click, then st.rerun).

def submit_login() -> None:
    sign_in(st.session_state.get("login_user", ""), st.session_state.get("login_pass", ""))


def sign_out() -> None:
    for k in ("user", "history", "pending"):
        st.session_state.pop(k, None)


def clear_chat(user_id: int) -> None:
    st.session_state.history = []
    forget(user_id)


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


def initials(name: str) -> str:
    parts = [p for p in name.split() if p[:1].isalpha()]
    return ("".join(p[0] for p in parts[:2]) or "?").upper()


# The sign-in page shows one real exchange: an administrator's question, the
# reference SQL for it (evals/questions_02_joins.yaml), and the rows the
# database returns for it.
SPECIMEN_Q = "What is the average CGPA on each degree programme?"
SPECIMEN_SQL = ("<b>SELECT</b> p.title, round(avg(latest.cgpa), 2) <b>AS</b> avg_cgpa\n"
                "<b>FROM</b> (latest CGPA per student) latest\n"
                "<b>JOIN</b> students st <b>ON</b> ...\n<b>JOIN</b> programmes p <b>ON</b> ...\n"
                "<b>GROUP BY</b> p.title <b>ORDER BY</b> avg_cgpa <b>DESC</b>;").replace("\n", "<br>")
SPECIMEN_ROWS = [("BS Mathematics", "3.11"), ("BS Information Technology", "3.02"),
                 ("BS Software Engineering", "2.97")]


def login_screen() -> None:
    rows = "".join(f'<tr><td>{t}</td><td class="n">{v}</td></tr>' for t, v in SPECIMEN_ROWS)
    with st.container(key="signin"):
        left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown(f"""
          <div class="hero-panel">
            <div class="wordmark">{logo_svg(40)}<span>SQLina</span></div>
            <div class="brand">Ask your university records in plain English.</div>
            <div class="lede">Courses, marks, attendance and fees. SQLina writes the SQL, runs it as your
            account, and shows you the query so you can check the answer.</div>
            <div class="specimen" aria-label="An example question and answer">
              <div class="sp-q"><i>AD</i><span>{SPECIMEN_Q}</span></div>
              <div class="sp-sql">{SPECIMEN_SQL}</div>
              <table class="sp-rows">{rows}</table>
              <div class="sp-foot">8 programmes returned, 3 shown</div>
            </div>
            <div class="trust">
              <div><b>Students</b><span>Their own courses, marks, attendance and fees</span></div>
              <div><b>Teachers</b><span>Students in the sections they teach</span></div>
              <div><b>Administrators</b><span>Every record in the university</span></div>
            </div>
          </div>""", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="signin-h">Sign in</div><div class="signin-sub">'
                    'The database, not the question, decides what you can see.</div>',
                    unsafe_allow_html=True)
        with st.form("login", clear_on_submit=False):
            st.text_input("Username", placeholder="student043", key="login_user")
            st.text_input("Password", type="password", key="login_pass")
            st.form_submit_button("Sign in", use_container_width=True, on_click=submit_login)
        if st.session_state.get("login_error"):
            st.error(st.session_state.login_error)

        st.markdown('<div class="acct-h">Or pick a demo account</div>', unsafe_allow_html=True)
        avatars = []
        with st.container(key="accounts"):
            for uname, blurb in DEMO_ACCOUNTS:
                u = lookup_user(uname)
                if u is None:
                    continue
                avatars.append(f'.st-key-acct_{uname} button {{ --initials: "{initials(u["name"])}"; '
                               f'--role: {ROLE_COLOR[u["role"]]}; }}')
                label = f"**{u['name']}**, {ROLE_NAME[u['role']].lower()}  \n{blurb}"
                st.button(label, key=f"acct_{uname}", use_container_width=True,
                          on_click=sign_in, args=(uname, DEMO_PASSWORD))
        st.markdown(f"<style>{''.join(avatars)}</style>"
                    f'<div class="note">These are real accounts in the database. '
                    f'They all use the password <code>{DEMO_PASSWORD}</code>.</div>', unsafe_allow_html=True)


def sidebar(user: dict) -> str:
    with st.sidebar:
        color = ROLE_COLOR[user["role"]]
        st.markdown(f"""
          <div class="side-brand">{logo_svg(34)}<span>SQLina</span></div>
          <div class="who">
            <div class="who-top">
              <div class="av" style="background:{color};">{html.escape(initials(user['name']))}</div>
              <div><div class="id-name">{html.escape(user['name'])}</div>
                <span class="id-role" style="background:{color};">{ROLE_NAME[user['role']]}</span></div>
            </div>
            <div class="id-line">{describe(user)}</div>
            <div class="id-line">Signed in as <code>{html.escape(user['username'])}</code></div>
          </div>
          <hr class="id-rule">""", unsafe_allow_html=True)

        version_label = st.selectbox("Agent version", list(VERSIONS))
        left = llm.remaining_today()
        pct = max(0, min(100, round(100 * left / llm.DAILY_TOKEN_BUDGET)))
        fallback_text = (f", falls back to <code>{html.escape(llm.FALLBACK_MODEL)}</code>"
                         if llm.FALLBACK_MODEL else "")
        st.markdown(f"""
          <hr class="id-rule">
          <div class="budget">Free tokens left today<b>{left:,}</b></div>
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
            if notes:
                st.button("Forget notes", key="forget_notes", on_click=forget_notes, args=(user["user_id"],))
            st.markdown('<hr class="id-rule">', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.button("Clear chat", on_click=clear_chat, args=(user["user_id"],))
        c2.button("Sign out", on_click=sign_out)
    return VERSIONS[version_label]


def render_question(question: str, vlabel: str) -> None:
    st.markdown(f'<div class="asked">{html.escape(question)}</div>'
                f'<div class="asked-meta">Asked with {html.escape(vlabel)}</div>', unsafe_allow_html=True)


def chat_screen(user: dict) -> None:
    version = sidebar(user)
    first = html.escape(user["name"].split()[0]) if user["role"] != "admin" else "Administrator"
    st.markdown(f'<div class="banner"><div class="hello">Welcome back, {first}</div>'
                '<h1 class="page-h">Ask SQLina about your records</h1>'
                '<p class="page-sub">Type a question in plain English. You get the answer as a table, '
                'with the SQL query that produced it so anyone can check it.</p>'
                f'{pipeline_html(version)}</div>', unsafe_allow_html=True)

    st.session_state.setdefault("history", [])

    # The question box sits under the banner and the newest answer appears right
    # below it, so nothing ever needs scrolling to find.
    with st.container(key="askbox"):
        typed = st.chat_input("Ask about grades, attendance, fees or courses")
    question = typed or st.session_state.pop("pending", None)
    if question:
        vlabel = next(k for k, v in VERSIONS.items() if v == version)
        with st.chat_message("user", avatar=":material/person:"):
            render_question(question, vlabel)
        item = {"question": question, "version": vlabel}
        with st.chat_message("assistant", avatar=":material/table_view:"):
            steps: list[str] = []
            with st.status("SQLina is working...", expanded=True) as box:
                def on_step(node: str, upd: dict) -> None:
                    steps.append(step_line(node, upd))
                    box.write(steps[-1])
                try:
                    item["out"] = ask(version, question, user["role"], user["user_id"],
                                      on_step=on_step)
                    box.update(label=f"Done in {len(steps)} steps" if steps else "Done",
                               state="complete")
                except llm.BudgetExceeded as exc:
                    item["error"] = f"Today's free-tier budget is used up. It resets tomorrow. {exc}"
                    box.update(label="Stopped", state="error")
                except Exception as exc:  # keep the demo alive whatever happens
                    item["error"] = f"The system hit an error: {exc}"
                    box.update(label="Stopped", state="error")
            item["steps"] = steps
        st.session_state.history.append(item)
        st.rerun()

    if not st.session_state.history:
        st.markdown('<div class="try">Try asking</div>', unsafe_allow_html=True)
        with st.container(key="examples", horizontal=True, gap="small"):
            for i, q in enumerate(EXAMPLES[user["role"]]):
                st.button(q, key=f"ex_{i}", width="content",
                          on_click=st.session_state.__setitem__, args=("pending", q))

    # Newest first, each question above its answer.
    history = st.session_state.history
    for n in range(len(history) - 1, -1, -1):
        item = history[n]
        if n < len(history) - 1:
            st.markdown('<hr class="turn-rule">', unsafe_allow_html=True)
        with st.chat_message("user", avatar=":material/person:"):
            render_question(item["question"], item["version"])
        with st.chat_message("assistant", avatar=":material/table_view:"):
            if "out" in item:
                if item.get("steps"):
                    with st.expander(f"Agent steps ({len(item['steps'])})"):
                        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(item["steps"], 1)))
                show_result(item["out"], n)
            else:
                with st.container(key=f"sheet-error-{n}"):
                    st.markdown(f'<div class="verdict error">Could not answer</div><div class="reply">'
                                f'{html.escape(item["error"])}</div>', unsafe_allow_html=True)


_ICON_FILE = Path(__file__).resolve().parent.parent / "docs" / "assets" / "logo-128.png"
ICON = str(_ICON_FILE) if _ICON_FILE.exists() else ":material/school:"


@st.cache_resource(show_spinner=False)
def warm_up() -> threading.Thread:
    """Import the agents in the background once, when the server starts.
    LangGraph and the agent modules take about 10 s to import the first time;
    without this the first sign-in and the first question would wait for it."""
    def load() -> None:
        for name in ("v0", "v1", "v2", "v3", "v4", "v5"):
            try:
                importlib.import_module(f"agent.{name}")
            except Exception:
                pass
    thread = threading.Thread(target=load, name="warm-up", daemon=True)
    thread.start()
    return thread


def main() -> None:
    warm_up()
    st.set_page_config(page_title="SQLina: Academic Records Assistant", page_icon=ICON,
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if "user" not in st.session_state:
        login_screen()
    else:
        chat_screen(st.session_state.user)


main()

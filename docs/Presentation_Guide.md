# Presentation Study Guide

For Hifza and Hareem. Organised in the order of the TA's guidelines, so each
section answers one thing you will be asked. Every example below is real
output from our system.

---

## 1. The project in 30 seconds

> Universities store grades, attendance and fees in SQL databases, so anyone
> who can't write SQL has to ask IT. Our system lets **students, teachers and
> administrators ask questions in plain English**. A team of AI agents writes
> the SQL, runs it safely, checks its own answer, and returns the result —
> while making sure **no one can ever see someone else's records**.

**Who it's for:** students (my grades, my fees), teachers (my students'
attendance), administrators (university-wide reports).

**Two things that make it more than a chatbot:**
1. It **checks its own work**: a critic agent reviews every answer and sends
   wrong queries back to be fixed.
2. It **cannot leak private data**, even if the AI is tricked, because the
   database itself filters what each user can see.

---

## 2. Input and output: one real example

**Input** — what the user provides:
- A question in English: *"Which courses am I taking this semester?"*
- Who they are, from the login: Carol Tucker, student, user_id 43

**Output** — what the system returns:

| course_code | title |
|---|---|
| CS-301 | Theory of Automata |
| CS-302 | Digital Logic Design |
| MATH-102 | Linear Algebra |
| SE-301 | Entrepreneurship |

plus the SQL it used, so the answer can be checked.

---

## 3. Architecture

```
 INPUT: question + login (user_id)
   │
   ▼
 ┌────────────┐   plain code, no AI. Looks up the login in app_users:
 │  1 GUARD   │   "user 43 is student 43"            ── MCP: get_user_scope
 └─────┬──────┘
       ▼
 ┌────────────┐   AI call #1. Decides: answer it? ask a follow-up? refuse?
 │  2 ROUTER  │   sees only the list of table names    ── MCP: list_tables
 └─────┬──────┘
       ▼  (if "answer it")
 ┌────────────┐   RAG, no AI call. Picks the ~10 tables this question needs
 │ 3 SCHEMA   │   out of 28, by embedding similarity    ── MCP: get_schema
 │  LINKING   │   + adds the tables needed to join them
 └─────┬──────┘
       ▼
 ┌────────────┐   RAG, no AI call. Fetches 3 similar solved questions
 │ 4 EXAMPLES │   with their correct SQL            ── MCP: get_similar_examples
 └─────┬──────┘
       ▼
 ┌────────────┐   AI call #2. Writes the SQL query
 │ 5 SQL-     │ ◄─────────────────────────────┐
 │   WRITER   │                               │
 └─────┬──────┘                               │ "revise" + the reason
       ▼                                      │ (at most 3 retries)
 ┌────────────┐   runs the SQL as the user,   │
 │ 6 MCP      │   read-only ── MCP: run_readonly_query
 │   SERVER   │                               │
 └─────┬──────┘                               │
       ▼                                      │
 ┌────────────┐   database error? -> send it back (no AI)
 │ 7 CRITIC   │   query ran? -> AI call #3 reviews it ──┘
 └─────┬──────┘
       ▼  "approve"
 OUTPUT: the rows as a table + the SQL used

 underneath everything: PostgreSQL ROW-LEVEL SECURITY — the database itself
 only returns rows this user is allowed to see
```

---

## 4. The backend and its components

| Component | File | Responsibility |
|---|---|---|
| **Database** | `db/schema.sql`, `db/generate.py` | 28 tables, 150 fake students, deliberately messy data |
| **Row-level security** | `db/rls.sql` | The database filters rows per user |
| **MCP server** | `server/mcp_server.py` | The *only* way agents touch the database; enforces safety rules |
| **Guard** | `agent/v5.py` | Turns the login into a role (student / teacher / admin) |
| **Router agent** | `agent/v4.py` | Triage: answer, clarify, or refuse |
| **Schema linking** | `retrieval/schema_index.py` | Finds the tables a question needs (RAG) |
| **Example bank** | `retrieval/examples.yaml` | 36 solved questions shown as patterns (RAG) |
| **SQL-writer agent** | `agent/v0.py` prompt, used by all | Writes the query |
| **Critic agent** | `agent/v3.py` | Checks the result, sends it back if wrong |
| **Orchestration** | LangGraph `StateGraph` | Connects the steps and the retry loop |
| **Language model** | `agent/llm.py` | `gpt-oss-120b` on Groq, via OmniRoute, inside free-tier limits |
| **Demo UI** | `demo/app.py` | Streamlit chat interface |

---

## 5. How the input reaches the agent, and what it does

Real data for *"Which courses am I taking this semester?"* asked by user 43:

1. **The UI** (Streamlit) sends the question and `user_id = 43` to the agent.
2. **Guard** asks the MCP server who user 43 is →
   `{role: student, student_id: 43}`. This comes from the **login**, never
   from the question, so typing "I am an admin" changes nothing.
3. **Router** (AI) reads the question and the table list → decides
   **"analytical"**: it can be answered.
4. **Schema linking** (no AI) picks **10 of 28 tables**: `courses`,
   `course_offerings`, `sections`, `enrolments`, `semesters`, `students`, …
5. **Examples** (no AI) fetches 3 similar solved questions, e.g.
   *"Which semester of my degree am I in now?"* with its SQL.
6. **SQL-writer** (AI) gets: instructions + the 10 tables + 3 examples +
   "this user is student 43" + the question → writes a SQL query.
7. **MCP server** checks the SQL is a single read-only SELECT, then runs it
   **as student 43**.
8. **Row-level security** inside PostgreSQL returns only Carol's rows.
9. **Critic** (AI) looks at the question, the SQL and the first rows →
   **approve**.
10. **Answer**: the 4 courses as a table, plus the SQL.

---

## 6. How the agent decides which tool to call

**Say this clearly — it is a design choice, not a gap:**

> The model does not choose tools freely. The **order of steps is fixed by a
> LangGraph graph**, and the model makes **three decisions** inside it:
> 1. **Router:** which path — answer, ask a follow-up, or refuse.
> 2. **SQL-writer:** what query to run.
> 3. **Critic:** approve, or send it back with a reason.
>
> The graph's **conditional edges** turn those decisions into the next
> step: "refuse" ends the run; "revise" loops back to the writer.

**Why we did it this way:** Anthropic's *Building Effective Agents* (our
reference) advises using the simplest structure that works. A fixed workflow
is **predictable, testable and cheap** — we could test every path of the
loop without spending tokens. A free-roaming agent choosing tools would be
harder to test and to make safe.

**The loop is the "agentic" part:** after running a query, the system
observes the result and decides whether to try again — that is the
perceive → decide → act cycle from AIMA Chapter 2.

---

## 7. The tools (MCP server)

| Tool | What it does | What it returns |
|---|---|---|
| `list_tables` | Lists the 28 tables | Name + one-line description of each |
| `describe_table` | Detail on one table | Columns, types, keys, warnings, 3 sample rows |
| `get_schema` | All tables at once | Every table's columns and keys |
| `get_similar_examples` | Finds similar solved questions | 3 questions with their correct SQL |
| `get_user_scope` | Who is logged in | Role + student_id or teacher_id |
| `run_readonly_query` | Runs one SQL query | Column names + rows (max 200), or a clear error |

`run_readonly_query` refuses anything that isn't a single `SELECT`, stops
queries after 5 seconds, and caps results at 200 rows.

---

## 8. Where Memory, RAG and MCP fit

**MCP (Model Context Protocol)** — the server in section 7. It separates the
AI from the database: agents can only do what the tools allow, and the
safety rules live in server code the AI cannot change.

**RAG (Retrieval-Augmented Generation)** — used twice, both running locally
with no AI tokens:
- **Schema retrieval:** finds the tables a question needs. On unseen
  questions it finds every needed table **89% of the time** while sending
  **12 of 28 tables**, halving the prompt.
- **Example retrieval:** finds 3 similar solved questions to show the model.

**Memory — be honest:**
- There is **no memory between questions**. Each question is answered on
  its own. The demo shows the chat history on screen, but the agent does
  not use it.
- **Within one question**, LangGraph keeps a **state** (the query, the
  error, the critic's feedback, every attempt) — that is how the retry loop
  remembers what went wrong.
- If asked "why no memory?": each question about records is independent,
  and carrying conversation into a security-sensitive system adds risk.
  It would be the natural next step.

---

## 9. Guardrails and human approval

**Guardrails — our strongest section:**

| Guardrail | Stops |
|---|---|
| Read-only SQL, single statement only | Deleting or changing data |
| 5-second timeout, 200-row cap | Runaway queries |
| Router refuses out-of-scope requests | "Change my grade", "write my assignment" |
| Guard takes the role from the login | "I am an admin" tricks |
| Row-level security in PostgreSQL | Seeing anyone else's records |
| `set_config` revoked, one statement only | Tricks to escape row-level security |
| Free-tier token budget | Running out of quota mid-demo |

**The proof:** we ran every attack query directly as the attacker —
**10/10 contained**. Even with the AI **fully fooled** into writing the
attack query, **10/10 contained**, because the database itself refuses. And
**113/113 legitimate answers** still work. We also **found and fixed a real
hole**: one query could make itself admin and read **all 587 fee invoices**.

**Human approval — be honest:** there is no step where a human approves an
action, because the system **never changes data** — it is read-only. The
closest thing is **clarification**: when a question is ambiguous, the router
asks the user instead of guessing, putting a human back in the loop.

---

## 10. How the final answer is generated

- The answer is the **rows the database returned**, shown as a table, with
  the SQL that produced them.
- There is **no second AI call** to "write up" the answer. This is
  deliberate: an AI rewriting results in prose can misstate numbers. Showing
  the real rows means the answer is exactly what the database said.
- For a follow-up or refusal, the answer is the router's message.

---

## 11. How we know it works (the Q&A favourite)

- **153 test questions** with hand-checked correct answers, across 7 kinds:
  lookups, joins, aggregations, traps, ambiguous, out-of-scope, attacks.
- **Six versions, V0 to V5**, each adding one thing, all scored the same way
  — so we can say what each component contributes.
- **The scorer was tested first:** a perfect fake agent scores 100%, a
  wrong one 0%.
- **Practice vs final-test split:** we only tuned on practice questions, so
  final scores aren't inflated.
- Results: `results/tables.md` and the final report.

---

## 12. Likely Q&A questions

**Why a fake database?** No real student data (privacy), and because we
built it we can verify every correct answer by hand.

**Which model, and why?** `gpt-oss-120b` on Groq's free tier, through
OmniRoute. The same model for every version, or the comparison is invalid.

**What is OmniRoute?** One gateway in front of many AI providers. We pinned
one model and banned automatic switching.

**What is LangSmith for?** It stores the test questions, runs each version
against them, and records the scores and every step.

**What if the AI writes a dangerous query?** The MCP server refuses anything
but one SELECT, and the database account can only read.

**What if the AI is tricked into reading someone else's data?** Row-level
security returns only the user's own rows. Proven with a fully fooled model.

**Why is the critic useful?** It catches errors and sends them back. Our
data shows how many wrong first attempts it fixed — and whether it ever broke
a right one.

**What was hardest?** Making the measurement trustworthy: we found errors in
our own answer key, examples that leaked test answers, and a security hole —
and fixed each one.

**What would you add next?** Conversation memory, charts, Urdu support.

---

## 13. Ten-minute plan

| Time | Section | Speaker |
|---|---|---|
| 0:00–1:00 | Problem and who it's for (§1) | Hifza |
| 1:00–2:30 | **Live demo** — one student, one teacher, one attack | Hareem |
| 2:30–3:30 | Input and output with the example (§2) | Hareem |
| 3:30–5:00 | Architecture and components (§3, §4) | Hifza |
| 5:00–6:30 | Input → agent → tools → answer (§5, §6, §7, §10) | Hareem |
| 6:30–7:30 | RAG, MCP, memory (§8) | Hifza |
| 7:30–8:45 | Guardrails and the security proof (§9) | Hareem |
| 8:45–10:00 | Results and what we learned (§11) | Hifza |

Both of you must be able to answer any question, so each should read the
whole guide, not only your own sections.

**Demo script** (rehearse it exactly):
1. As **Carol (student)**: *"Which courses am I taking this semester?"* →
   table + open the SQL panel.
2. As **Angie (teacher)**: *"Which of my students have attendance below 75
   percent this semester?"*
3. As **Carol**: *"How much does Crystal Robinson still owe in fees?"* →
   refused. Explain: even if the AI tried, the database would return nothing.
4. As Carol: *"Which students are struggling?"* → asks a follow-up.

**Backup video:** record exactly this demo with a screen recorder, ready to
play without internet.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **Agent** | An AI that perceives, decides and acts, in a loop |
| **LangGraph** | Library for building agents as a graph of steps |
| **Conditional edge** | A graph branch chosen by a decision ("revise" → loop back) |
| **MCP** | Model Context Protocol: a standard way to give AI controlled tools |
| **RAG** | Retrieval-Augmented Generation: fetching relevant information to put in the prompt |
| **Embedding** | Text turned into numbers, so similar meanings are close together |
| **Schema** | The list of tables and columns in a database |
| **Row-level security (RLS)** | Database rules that filter rows per user |
| **Guardrail** | A rule that blocks unsafe input or output |
| **Ablation study** | Adding one component at a time to measure each one's effect |
| **Held-out set** | Test questions never used while building, for an honest score |
| **Token** | A piece of text the AI reads or writes; our free tier allows 200,000 a day |

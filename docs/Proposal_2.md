<style>
:root {
  --accent: #1a4f8a;
  --accent-soft: #eef3f9;
  --rule: #c9d6e4;
  --ink: #1a1a1a;
  --muted: #55606b;
}
body {
  color: var(--ink);
  line-height: 1.5;
}
h1 {
  color: var(--accent);
  font-size: 22pt;
  letter-spacing: -0.4px;
  border-bottom: 2.5px solid var(--accent);
  padding-bottom: 8px;
  margin-bottom: 4px;
}
h2 {
  color: var(--accent);
  font-size: 13.5pt;
  text-transform: uppercase;
  letter-spacing: 1.1px;
  margin-top: 22px;
  margin-bottom: 8px;
  padding-left: 9px;
  border-left: 4px solid var(--accent);
}
h3 {
  font-size: 11.5pt;
  color: var(--muted);
  margin-top: 14px;
  margin-bottom: 5px;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 9.5pt;
  margin: 10px 0 14px 0;
}
th {
  background: var(--accent);
  color: #fff;
  text-align: left;
  padding: 6px 9px;
  font-size: 9pt;
  letter-spacing: 0.4px;
}
td {
  border-bottom: 1px solid var(--rule);
  padding: 5px 9px;
  vertical-align: top;
}
tr:nth-child(even) td { background: var(--accent-soft); }
ul, ol { margin-top: 5px; margin-bottom: 10px; }
li { margin-bottom: 3px; }
blockquote {
  border-left: 4px solid var(--accent);
  background: var(--accent-soft);
  margin: 12px 0;
  padding: 9px 14px;
  font-style: normal;
  color: var(--ink);
}
code {
  background: var(--accent-soft);
  padding: 1px 4px;
  border-radius: 3px;
  font-size: 9pt;
}
strong { color: var(--accent); }
hr { border: none; border-top: 1px solid var(--rule); margin: 18px 0; }
</style>

# Proposal 2

## A Multi-Agent System for Natural-Language Querying of Academic Records

| | |
|---|---|
| **Group members** | Hareem Fatima — BCSF24M045 · Hifza Malook — BCSF24M038 |
| **Course** | Artificial Intelligence, Semester 05 |
| **Core technologies** | LangGraph · Model Context Protocol (MCP) · PostgreSQL · LangSmith |

---

## What we are building

A system that lets students, teachers and administrators ask questions about academic
records **in plain English** and get a correct, verified answer, without knowing SQL.

> **Student asks:** "Which courses am I missing prerequisites for?"
>
> **System replies:** "Two: CS-401 (needs CS-301, not yet passed) and CS-412 (needs
> MATH-204, currently enrolled)." — *and shows the SQL query it used*

Three things make it more than a single call to a language model:

- **Specialised agents** divide the work, each with one narrow job
- **A critic agent** checks every query against real database results before the answer is
  shown
- **Role-based access control** means a student can never see another student's records,
  no matter how the question is phrased

---

## The problem

- Academic data sits in SQL databases that only technical staff can query.
- A student wanting their missing prerequisites, or a teacher wanting at-risk students by
  attendance, must wait for IT or use rigid portal screens that answer only fixed
  questions.
- A single LLM call is unreliable on a real database. It picks the wrong table among
  similar ones, invents column names, misreads soft-deleted rows, and answers confidently
  when the query actually failed.
- **A wrong answer about grades or fees is worse than no answer.**
- Academic records are also confidential. A system that answers correctly but leaks one
  student's grades to another has failed, however accurate it is.

---

## How it works

A question flows through the agents in order. Analytical questions reach the database only
through the MCP server.

```
  User (identity and role come from the login session)
            │
            ▼
   GUARD  ·  plain code, no LLM  ·  role → access scope
            │
            ▼
   ROUTER agent  ·  conversational / ambiguous / analytical / out of scope
            │
            ├──► CLARIFICATION agent   (ambiguous: asks a follow-up)
            │
            ▼
   SCHEMA-LINKING agent  ·  finds the few tables that matter
            │
            ▼
   SQL-WRITER agent  ·  drafts the query          ◀───┐
            │                                         │
            ▼                                         │  feedback,
   MCP SERVER  ·  read-only · row cap · role filters   │  max 3 retries
            │                                         │
            ▼                                         │
   CRITIC agent  ·  valid? grounded? in scope?  ──────┘
            │
            ▼
   Verified answer + the SQL used

   PostgreSQL row-level security rejects unauthorised rows underneath all of this
```

### The agents

| Component | Type | Job |
|---|---|---|
| **Guard** | Plain code | Resolves the logged-in user to a role and access scope |
| **Router** | Agent | Decides if the question is conversational, analytical, ambiguous or out of scope |
| **Clarification** | Agent | Asks one targeted follow-up instead of guessing (e.g. "which semester?") |
| **Schema-linking** | Agent | Finds the relevant tables, columns and join keys out of 28 tables |
| **SQL-writer** | Agent | Drafts the query using only the linked schema and the user's scope |
| **Critic** | Agent | Runs the query, checks the result, sends feedback for up to 3 retries |

**Why the critic matters.** It does not judge the SQL by opinion. It runs it. A database
error like `no such column: final_grade` is a hard fact, and the SQL-writer uses that exact
error to fix its next attempt. This is what lets the system recover from its own mistakes.

**Why the guard is not an agent.** Mapping a logged-in user to their permitted records is a
lookup with exactly one right answer. Using a language model there would add cost and
create a failure mode where a security decision is made probabilistically.

---

## Access control

The user's role comes from their login session, **never from the question text**, so a
student cannot gain access by typing "I am an admin."

| Role | Can see | Cannot see |
|---|---|---|
| **Student** | Own enrolments, marks, grades, attendance, fees, timetable; course catalogue | Any other student's records |
| **Teacher** | Students in own sections: marks, attendance, grades; own timetable | Students outside own sections; fee and scholarship records |
| **Administrator** | All records | Nothing restricted (writes stay disabled for everyone) |

Enforced in three independent layers:

1. **Guard** attaches the user's scope to every request
2. **MCP server** applies row filters and column masking, and rejects any non-SELECT
   statement
3. **PostgreSQL row-level security** rejects unauthorised rows at the database engine

The third layer is the important one. Even if an agent generates a query asking for every
student's grades, the database returns only the rows that session is allowed to see. The
first two layers reduce the chance of such a query being written; the database makes its
success impossible.

---

## The database

- **28 tables in PostgreSQL**, synthetic data generated with Faker — no real student
  records, so there is no privacy risk.
- Covers departments, programmes, students, teachers, courses, offerings, sections,
  timetables, enrolments, assessments, grades, attendance, fees and scholarships.

### Deliberate traps

Real databases are messy. Ours is messy on purpose, so the agents solve a real problem:

| Trap | In our schema | A correct answer must |
|---|---|---|
| Soft-deleted rows | `students.deleted_at` | Exclude rows where `deleted_at` is set |
| Nullable columns | Missing marks for absent students | Tell "absent" apart from "zero" |
| Reused course codes | CS-301 offered in several semesters | Join through `course_offerings` and filter by semester |
| Inconsistent casing | 'Present', 'present', 'PRESENT' | Compare case-insensitively |
| Misleading names | `stu_xref`, `rec_hist` | Work out the meaning from descriptions and sample rows |
| Withdrawn courses | Rows in `rec_hist` marked 'withdrawn' | Exclude them from GPA and counts |

---

## Agent specification (PEAS)

| Element | Specification |
|---|---|
| **Performance measure** | Correct answers verified against the database; zero unauthorised disclosures; sensible refusals and clarifications; tool calls and latency per answer |
| **Environment** | A read-only PostgreSQL database behind an MCP server, the user's question and role, and the errors and result sets the database returns |
| **Actuators** | Retrieve schema and examples, run read-only queries, give feedback to another agent, ask a clarifying question, refuse, give a final answer |
| **Sensors** | Question text, user role, retrieved schema, SQL errors, result sets, messages from other agents |

**Environment type:** partially observable (no agent sees the whole schema at once) ·
multi-agent and cooperative · stochastic (the database is deterministic, model output is
not) · sequential (each retry depends on the last) · static · discrete.

---

## How we build it

We build the simplest version first and add one component at a time, so we can show what
each one contributes rather than assume it.

| Version | What is added |
|---|---|
| **V0** | One LLM call with the whole schema — the baseline |
| **V1** | Schema-linking agent |
| **V2** | Retrieval of similar solved examples |
| **V3** | SQL-writer and critic agents with a retry loop |
| **V4** | Router, refusal path and clarification agent |
| **V5** | Guard, MCP filters and row-level security |

Every version runs against the same fixed set of test questions on **LangSmith**, so each
step produces a number we can compare.

---

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python |
| Agent orchestration | LangGraph (`StateGraph` with conditional edges) |
| Tool protocol | Model Context Protocol, official Python SDK |
| Database | PostgreSQL with row-level security |
| Data generation | Faker, fixed seed for reproducibility |
| Retrieval | Embeddings with a vector store (Chroma) |
| Evaluation and tracing | LangSmith |
| Interface | Streamlit chat demo with role switching |

---

## What we will deliver

- A working multi-agent system that answers questions about academic records accurately
  and safely
- A reusable MCP server giving safe, role-aware database access
- A 28-table synthetic academic database with built-in data-quality traps
- Measured results showing what each agent contributes, from V0 to V5
- A Streamlit demo where the viewer can switch between student, teacher and administrator
  roles
- Final report and source code on GitHub

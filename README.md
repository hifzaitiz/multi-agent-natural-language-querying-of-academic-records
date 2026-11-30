# Academic NL2SQL Agent

A multi-agent system that lets students, teachers and administrators ask questions about
academic records in plain English and get a correct, verified answer, without knowing SQL.

**Semester project — Artificial Intelligence, Semester 05, FCIT**

| Group member | Roll number |
|---|---|
| Hifza Malook | BCSF24M038 |
| Hareem Fatima | BCSF24M045 |

Full proposal: [`docs/Proposal_2.pdf`](docs/Proposal_2.pdf)

---

## What it does

> **Student asks:** "Which courses am I missing prerequisites for?"
>
> **System replies:** "Two: CS-401 (needs CS-301, not yet passed) and CS-412 (needs
> MATH-204, currently enrolled)." — and shows the SQL it used.

Three things make it more than a single LLM call:

- **Specialised agents**, each with one narrow job
- **A critic agent** that runs every query against the real database and feeds errors back
  for up to 3 retries
- **Role-based access control**, so a student can never see another student's records

## Architecture

```
User (identity and role from the login session)
   │
   ▼
GUARD           plain code, no LLM — role to access scope
   │
   ▼
ROUTER          conversational / ambiguous / analytical / out of scope
   │
   ├──► CLARIFICATION   asks one targeted follow-up
   │
   ▼
SCHEMA-LINKING  finds the few tables that matter out of 28
   │
   ▼
SQL-WRITER      drafts the query               ◀────┐
   │                                                │ feedback,
   ▼                                                │ max 3 retries
MCP SERVER      read-only · row cap · role filters  │
   │                                                │
   ▼                                                │
CRITIC          valid? grounded? in scope?  ────────┘
   │
   ▼
Verified answer + the SQL used

PostgreSQL row-level security rejects unauthorised rows beneath all of this
```

## Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Agent orchestration | LangGraph |
| Tool protocol | Model Context Protocol (MCP) |
| Database | PostgreSQL with row-level security |
| Data generation | Faker, fixed seed |
| Retrieval | Embeddings with Chroma |
| Evaluation and tracing | LangSmith |
| Interface | Streamlit |

## Planned layout

```
db/          schema, synthetic data generator
server/      MCP server exposing read-only, role-scoped tools
agent/       LangGraph graph, nodes, prompts
retrieval/   schema and example indexing
evals/       LangSmith dataset and evaluators
viewer/      Streamlit demo with role switching
docs/        proposal and report
```

## Build order

Each version adds one component and is measured against the same test set.

| Version | Adds |
|---|---|
| V0 | One LLM call with the whole schema — baseline |
| V1 | Schema-linking agent |
| V2 | Retrieval of similar solved examples |
| V3 | SQL-writer and critic agents with a retry loop |
| V4 | Router, refusal path and clarification agent |
| V5 | Guard, MCP filters and row-level security |

## Status

Proposal stage. Implementation has not started.

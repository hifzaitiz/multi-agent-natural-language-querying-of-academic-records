# Multi-Agent Natural-Language Querying of Academic Records

Ask questions about university academic records in plain English — as a
student, a teacher or an administrator — and get a verified answer, without
writing SQL.

**Semester project — Artificial Intelligence, Semester 05, FCIT**

| Group member | Roll number |
|---|---|
| Hifza Malook | BCSF24M038 |
| Hareem Fatima | BCSF24M045 |

- Final report: [`docs/Final_Report.md`](docs/Final_Report.md)
- Proposal: [`docs/Proposal_2.pdf`](docs/Proposal_2.pdf)
- Results tables: [`results/tables.md`](results/tables.md)

---

## What it does

> **Student asks:** "Which courses am I taking this semester?"
>
> **System:** writes SQL, runs it through a read-only MCP server, has a critic
> agent check the result, and answers with the rows and the SQL used.

- **Specialised agents**, built with LangGraph: a router, a SQL-writer and a critic
- **Schema retrieval** sends the model only the tables it needs, found locally by embeddings
- **Solved examples** show the model similar worked questions
- **A critic loop** feeds database errors back and retries, up to 3 times
- **Access control** in three layers — guard, MCP server, PostgreSQL row-level security —
  so a student can never see another student's records, whatever the model writes

## Six versions, one component at a time

| Version | Adds |
|---|---|
| V0 | Baseline: one model call, all 28 tables in the prompt |
| V1 | Schema retrieval |
| V2 | Three solved examples |
| V3 | SQL-writer + critic, retry loop |
| V4 | Router: answer, clarify or refuse |
| V5 | Access control |

Each version changes exactly one thing, so the difference between adjacent
versions measures that component.

## Architecture

```
User (role from login) -> GUARD -> ROUTER -> SCHEMA LINKING + EXAMPLES
                                                     |
                          answer <- CRITIC <- MCP SERVER <- SQL-WRITER
                                       |____ revise, at most 3 retries ____^

PostgreSQL row-level security filters every row underneath
```

## Repository layout

```
db/        schema (28 tables), seeded data generator, row-level security
server/    MCP server: the agents' only route to the database
agent/     V0 to V5, and a stand-in-model test for each
retrieval/ schema linking and the 36 solved examples
evals/     153 test questions, scorer, verifier, LangSmith runner,
           retrieval benchmark, leakage check, security test, table builder
results/   saved agent answers behind every reported number
demo/      Streamlit demo
docs/      proposal and final report
```

## Running it

```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env                 # then fill in the keys

docker compose up -d                   # PostgreSQL
python db/generate.py                  # data + row-level security

python evals/selftest_scorer.py        # scorer validation: 100% / 0%
python evals/security_test.py          # access control, no model needed
python evals/retrieval_benchmark.py    # schema retrieval, no model needed
python evals/judge_eval.py             # 10 questions, LLM-as-judge (~29K + ~7K tokens)

streamlit run demo/app.py              # interactive demo, http://localhost:8501
python demo/test_ui.py                 # 19 browser checks of the demo, no model needed
```

### Signing in to the demo

The demo signs in against the `app_users` table. The schema has no password
column, so every account uses the demo password **`demo123`**. A real
deployment would use the university's single sign-on instead.

| Username | Who | Can see |
|---|---|---|
| `student043` | Carol Tucker, student | her own courses, marks, attendance and fees |
| `student028` | Crystal Robinson, student | her own records; she still owes fees |
| `teacher003` | Angie Henderson, teacher | students in the sections she teaches |
| `admin1` | Administrator | every record |

There is no sign-up: accounts are issued by the university and linked to a
student or teacher record. After sign-in the app passes only the user's id
to the agents; in V5 the guard looks up the role and PostgreSQL row-level
security filters every query, whatever the question says.

`demo/test_ui.py` uses Playwright with the installed Google Chrome.

Model calls go through [OmniRoute](https://github.com/cheaper-inference/OmniRoute)
with Groq connected, using `groq/openai/gpt-oss-120b`. Every version must use
this same model; the experiment runner refuses automatic model selection.

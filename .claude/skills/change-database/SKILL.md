---
name: change-database
description: Move SQLina from PostgreSQL to another database (SQL Server, Oracle, MySQL, SQLite or similar). Use when the user asks to change, swap, port or migrate the database engine, or asks what has to change to run on a different database.
---

# Change the database engine

SQLina's agents (V0 to V5) never connect to the database. They only call the six
MCP tools in `server/mcp_server.py`. So a database swap is a change to the MCP
server, the database files, the SQL the model is taught to write, and the scorer.
The graphs, memory, OmniRoute, LangSmith and the UI layout stay as they are.

Work through the steps in order and check each one before moving on.

## 0. Ask first

Ask the user which database they want and whether it's for a real migration or
just an experiment on a branch. If they haven't said, recommend working on a new
branch (`git switch -c db-<name>`). Never commit to main without asking.

Then run the scanner to see how much SQL needs rewriting:

```bash
venv/Scripts/python .claude/skills/change-database/scan_pg_syntax.py
```

It lists every PostgreSQL-only construct in the worked examples, the test-set
answer keys and the server code, file by file.

## 1. Check that the target can enforce row-level security

This is the deciding step. Security rests on `db/rls.sql`: policies that read
`app.role`, `app.student_id` and `app.teacher_id` from the session and filter
every row. Pick the matching approach:

| Target | Row-level security | What to build |
|---|---|---|
| SQL Server | Yes: security policies with a predicate function | `CREATE SECURITY POLICY` + inline table function reading `SESSION_CONTEXT(N'role')`. Set it with `sp_set_session_context`. |
| Oracle | Yes: Virtual Private Database (`DBMS_RLS`) | Policy functions reading `SYS_CONTEXT('app_ctx', 'role')`, set through an application context package. |
| MySQL / MariaDB | No | One view per protected table that filters on a session variable, and grant `agent_ro` only the views. Weaker: say so to the user. |
| SQLite | No, and no users or grants | Only for a toy demo. The server must rewrite or wrap every query itself. Tell the user the security results would no longer hold. |

If the target has no row-level security, stop and confirm with the user before
continuing, because the 10/10 attack result and the bypass tests would no
longer be valid.

## 2. Port the database files

- `db/schema.sql`: convert types (`serial` to `IDENTITY`/`AUTO_INCREMENT`,
  `numeric` stays mostly, `boolean` to `bit`/`tinyint(1)` where needed, `text` to
  `nvarchar(max)`/`varchar`), `CHECK` constraints and table comments
  (`COMMENT ON` has no equivalent in SQL Server: use extended properties).
  `list_tables` shows those comments to the router, so keep them.
- `db/rls.sql`: rewrite with the approach from step 1. Keep the two roles: the
  owner and the limited `agent_ro` login that can only read.
  Keep the equivalent of `REVOKE EXECUTE ON set_config FROM PUBLIC`: the agent's
  SQL must not be able to change its own identity.
- `db/generate.py`: swap `psycopg` for the new driver and fix any
  PostgreSQL-only insert syntax. Keep the random seed so the data stays the same.
- `docker-compose.yml`: replace the `academic_db` service with the new image.
  Keep a port that doesn't clash with 5433 if both run side by side.
- `requirements.txt`: add the new driver (`pyodbc`, `oracledb`, `mysql-connector-python`).
- `.env.example`: update `DATABASE_URL` and `AGENT_DATABASE_URL`. Never print or
  commit the real `.env`.

## 3. Port the MCP server (`server/mcp_server.py`)

Keep every tool's name, arguments and output shape the same. That is the
contract the agents rely on. Change only what is inside:

- `_conn()` / `_agent_conn()`: the new driver, a read-only session and a
  5-second statement timeout in the new database's syntax.
- `_fetch_scoped()`: replace the three `SET LOCAL app.*` lines with the target's
  session-context call (step 1). It must still be scoped to one transaction
  and always rolled back, and still send the agent's SQL as one statement.
- `check_read_only()`: keep it. Add the target's own write words (for example
  `MERGE`, `EXEC`, `REPLACE`, `PRAGMA`, `ATTACH`).
- `list_tables` / `get_schema` / `describe_table`: replace the `pg_class`,
  `pg_attribute` and `pg_constraint` queries with the target's catalogue
  (`INFORMATION_SCHEMA` plus `sys.*` or `ALL_TAB_COLUMNS` etc.).
- The error handlers: map `QueryCanceled` and `ReadOnlySqlTransaction` to the
  new driver's exceptions so timeouts and blocked writes still return a clean
  error to the agent.

## 4. Teach the model the new dialect

- Prompts: `agent/v0.py` says "writing PostgreSQL queries", `agent/v3.py` says
  "(PostgreSQL)". V1, V2, V4 and V5 reuse these, so change these two places.
- `retrieval/examples.yaml`: rewrite all 36 worked examples. The scanner shows
  which ones use `DISTINCT ON`, `FILTER (WHERE ...)`, `::type`, `ILIKE`,
  `LIMIT`, `||` and similar.
- `evals/questions_*.yaml`: rewrite each `reference_sql` the scanner flags, then
  run `venv/Scripts/python evals/verify.py` to check that every answer key
  still runs and returns rows.

## 5. Other direct connections

These connect with `psycopg` directly and need the new driver:

- `evals/scorer.py`: runs the reference and agent SQL to compare results. Keep
  its read-only session and timeout.
- `evals/verify.py`
- `demo/app.py`: only the `lookup_user()` sign-in query.

## 6. Test, free checks first

Always set `LANGSMITH_TRACING=false`. The model checks cost Groq tokens and the
LangSmith free plan is nearly used up, so run the free checks first and stop on
any failure.

```bash
export LANGSMITH_TRACING=false
venv/Scripts/python server/test_mcp_server.py      # expect 113/113
venv/Scripts/python evals/security_test.py         # expect 10/10 contained, 6/6 bypasses refused
venv/Scripts/python evals/selftest_scorer.py       # scorer still tells right from wrong
venv/Scripts/python agent/test_v5_pipeline.py      # "V5 PIPELINE VERIFIED"
venv/Scripts/python agent/test_memory.py           # "MEMORY VERIFIED"
venv/Scripts/python demo/test_ui.py                # 19/19 (needs the demo running)
```

Only after all of these pass, and only if the user agrees, ask one or two real
questions through V5 (about 3,000 tokens each). Run a new LangSmith experiment
only if the user asks for one, because each question there is a trace.

## 7. Report

Tell the user, in plain words:

- which files changed
- how row-level security is done on the new database, and whether it's as
  strong as PostgreSQL's
- each test's result, copied from the output
- that the scored results in the slides came from PostgreSQL, so they don't
  carry over until the experiments are re-run

Commit or push only when the user asks. Before committing, check that `.env` is
not staged and grep the staged diff for `lsv2_|gsk_`.

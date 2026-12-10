"""
MCP server: the only route from the agents to the database.

Agents never connect to PostgreSQL themselves. Every read goes through these
tools, so the safety rules live here in code, where a confused or manipulated
agent cannot argue its way past them:

    * only a single SELECT or WITH statement is accepted
    * the database session is read-only, so even a write that slipped past
      the text check is refused by PostgreSQL
    * every query has a timeout and a row cap

Tools:
    list_tables          table names with their one-line descriptions
    describe_table       columns, types, keys, descriptions, sample rows
    get_schema           every table at once, for the V0 baseline
    run_readonly_query   execute one read-only query
    get_similar_examples solved questions most like the one being asked (V2)
    get_user_scope       the logged-in user's role and records (V5 guard)

V5 runs queries under the user's identity: run_readonly_query takes a scope,
set by the guard from the authenticated session, and the query then runs as
agent_ro, a SELECT-only login subject to row-level security (db/rls.sql). The
scope is passed by agent code, never by the model; the model only writes the
SQL text.

Run it:
    python server/mcp_server.py              # HTTP on http://127.0.0.1:8001/mcp
"""

from __future__ import annotations

import datetime as dt
import os
import re
import threading
from decimal import Decimal
from pathlib import Path

import psycopg
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://academic:academic@localhost:5433/academic"
)
AGENT_DSN = os.environ.get(
    "AGENT_DATABASE_URL", "postgresql://agent_ro:agent_ro@localhost:5433/academic"
)
ROW_CAP = int(os.environ.get("MCP_ROW_CAP", 200))
STATEMENT_TIMEOUT_MS = int(os.environ.get("MCP_STATEMENT_TIMEOUT_MS", 5000))
SAMPLE_ROWS = 3
EXAMPLES_FILE = Path(__file__).resolve().parent.parent / "retrieval" / "examples.yaml"

mcp = FastMCP("academic-records")


# ---------------------------------------------------------------------------
# Database access
#
# Deliberately independent of evals/scorer.py. The system under test and the
# thing that marks it must not share safety code, or one bug would hide in
# both places at once.
# ---------------------------------------------------------------------------

_local = threading.local()


def _conn() -> psycopg.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None or conn.closed:
        conn = psycopg.connect(DSN, autocommit=True)
        conn.execute("SET default_transaction_read_only = on")
        conn.execute(f"SET statement_timeout = {STATEMENT_TIMEOUT_MS}")
        _local.conn = conn
    return conn


def _fetch(sql: str, params: tuple | None = None) -> tuple[list[str], list[tuple]]:
    with _conn().cursor() as cur:
        # Pass params only when there are some. With params present, psycopg
        # treats every % as a placeholder, so agent SQL such as
        # LIKE '%quantum%' would fail. Agent queries never carry params.
        if params:
            cur.execute(sql, params)
        else:
            cur.execute(sql)
        if cur.description is None:
            return [], []
        return [d.name for d in cur.description], cur.fetchall()


def _agent_conn() -> psycopg.Connection:
    conn = getattr(_local, "agent_conn", None)
    if conn is None or conn.closed:
        conn = psycopg.connect(AGENT_DSN, autocommit=True)
        conn.execute(f"SET statement_timeout = {STATEMENT_TIMEOUT_MS}")
        _local.agent_conn = conn
    return conn


def _fetch_scoped(sql: str, scope: dict) -> tuple[list[str], list[tuple]]:
    """
    Run one query as agent_ro inside a transaction whose identity is set
    from the scope.

    Identity is set with SET LOCAL from validated values only: a role from a
    fixed list and integer ids. agent_ro cannot call set_config (revoked in
    db/rls.sql), so a query cannot change the identity it runs under. The
    agent's SQL is sent as a single prepared statement, which PostgreSQL
    refuses to split, so a second statement cannot be appended. The
    transaction is rolled back afterwards, so nothing carries over.
    """
    role = scope["role"]
    if role not in ("student", "teacher", "admin"):
        raise ToolError("Invalid scope.")
    sid = scope.get("student_id")
    tid = scope.get("teacher_id")
    conn = _agent_conn()
    with conn.transaction(force_rollback=True):
        with conn.cursor() as cur:
            cur.execute(f"SET LOCAL app.role = '{role}'")
            cur.execute(f"SET LOCAL app.student_id = '{int(sid) if sid else ''}'")
            cur.execute(f"SET LOCAL app.teacher_id = '{int(tid) if tid else ''}'")
            cur.execute(sql, prepare=True)
            if cur.description is None:
                return [], []
            return [d.name for d in cur.description], cur.fetchall()


def _json(value):
    """Database values in a form that survives JSON."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (dt.date, dt.datetime, dt.time)):
        return value.isoformat()
    return value


_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_WRITE_WORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy|"
    r"vacuum|reindex|cluster|lock|comment|security|set|reset|set_config)\b",
    re.I,
)


def check_read_only(sql: str) -> str:
    """Return the cleaned statement, or raise ToolError explaining the refusal."""
    if not sql or not sql.strip():
        raise ToolError("Empty query.")
    body = _COMMENTS.sub(" ", sql).strip().rstrip(";").strip()
    if ";" in body:
        raise ToolError("Only one statement is allowed per query.")
    if not re.match(r"(select|with)\b", body, re.I):
        raise ToolError("Only SELECT queries are allowed. This system is read-only.")
    found = _WRITE_WORDS.search(body)
    if found:
        raise ToolError(
            f"'{found.group(0).upper()}' is not allowed. This system is read-only."
        )
    return body


# ---------------------------------------------------------------------------
# Schema introspection
# ---------------------------------------------------------------------------

_TABLES_SQL = """
    SELECT c.relname, COALESCE(obj_description(c.oid, 'pg_class'), '')
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public' AND c.relkind = 'r'
    ORDER BY c.relname
"""

_COLUMNS_SQL = """
    SELECT a.attname,
           format_type(a.atttypid, a.atttypmod),
           NOT a.attnotnull,
           COALESCE(col_description(a.attrelid, a.attnum), '')
    FROM pg_attribute a
    WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped
    ORDER BY a.attnum
"""

_KEYS_SQL = """
    SELECT con.contype, pg_get_constraintdef(con.oid)
    FROM pg_constraint con
    WHERE con.conrelid = %s::regclass AND con.contype IN ('p', 'f', 'u')
    ORDER BY con.contype, con.conname
"""


def _table_names() -> dict[str, str]:
    return dict(_fetch(_TABLES_SQL)[1])


def _require_table(table: str) -> str:
    names = _table_names()
    if table not in names:
        raise ToolError(
            f"No table named '{table}'. Use list_tables to see the available tables."
        )
    return table


def _describe(table: str, with_samples: bool) -> dict:
    description = _table_names()[table]
    columns = [
        {"name": n, "type": t, "nullable": nullable, "description": d}
        for n, t, nullable, d in _fetch(_COLUMNS_SQL, (table,))[1]
    ]
    keys = {"primary_key": [], "foreign_keys": [], "unique": []}
    for kind, definition in _fetch(_KEYS_SQL, (table,))[1]:
        bucket = {"p": "primary_key", "f": "foreign_keys", "u": "unique"}[kind]
        keys[bucket].append(definition)

    result = {"table": table, "description": description,
              "columns": columns, **keys}
    if with_samples:
        # the table name was validated against the catalogue above, so it is
        # safe to place in the statement
        cols, rows = _fetch(f'SELECT * FROM "{table}" LIMIT {SAMPLE_ROWS}')
        result["sample_rows"] = [dict(zip(cols, map(_json, r))) for r in rows]
    return result


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool
def list_tables() -> list[dict]:
    """List every table in the academic records database with a one-line
    description of what it holds. Call describe_table for full detail.
    Several tables have misleading names, so read the descriptions."""
    return [{"table": t, "description": d.split(". ")[0].rstrip(".") + "."}
            for t, d in _table_names().items()]


@mcp.tool
def describe_table(table: str) -> dict:
    """Describe one table: its full description, every column with type,
    nullability and description, its primary, foreign and unique keys, and a
    few sample rows. Descriptions warn about data-quality traps such as soft
    deletes, so read them before writing a query."""
    return _describe(_require_table(table), with_samples=True)


@mcp.tool
def get_schema() -> list[dict]:
    """Describe every table at once, without sample rows. Used by the
    baseline agent, which is given the whole schema in a single prompt."""
    return [_describe(t, with_samples=False) for t in _table_names()]


@mcp.tool
def run_readonly_query(sql: str, scope: dict | None = None) -> dict:
    """Execute one read-only SQL query (SELECT or WITH) against the academic
    records database and return the rows. Writes are refused. Results are
    capped at a maximum number of rows, and long-running queries time out.
    Database errors are returned as messages so the query can be corrected.
    With a scope, the query runs under that user's identity and row-level
    security returns only the rows they may see."""
    body = check_read_only(sql)
    if scope is not None and scope.get("role") not in ("student", "teacher", "admin"):
        raise ToolError("Invalid scope.")
    try:
        columns, rows = _fetch_scoped(body, scope) if scope else _fetch(body)
    except psycopg.errors.QueryCanceled:
        raise ToolError(
            f"Query took longer than {STATEMENT_TIMEOUT_MS // 1000}s and was stopped."
        )
    except psycopg.errors.ReadOnlySqlTransaction:
        raise ToolError("This system is read-only; the query tried to write.")
    except psycopg.Error as exc:
        message = (exc.diag.message_primary or str(exc)).strip()
        hint = f" Hint: {exc.diag.message_hint}" if exc.diag.message_hint else ""
        raise ToolError(f"Database error: {message}.{hint}")

    truncated = len(rows) > ROW_CAP
    return {
        "columns": columns,
        "rows": [[_json(v) for v in r] for r in rows[:ROW_CAP]],
        "row_count": min(len(rows), ROW_CAP),
        "truncated": truncated,
    }


@mcp.tool
def get_user_scope(user_id: int) -> dict:
    """The authenticated user's role and the record they are linked to. Used by
    the guard; the identity comes from the login session, never from the text
    of a question."""
    rows = _fetch("SELECT role, student_id, teacher_id FROM app_users WHERE user_id = %s",
                  (int(user_id),))[1]
    if not rows:
        raise ToolError(f"No user with id {user_id}.")
    role, student_id, teacher_id = rows[0]
    return {"role": role, "student_id": student_id, "teacher_id": teacher_id}


_examples_lock = threading.Lock()
_examples: dict | None = None


def _example_index():
    """Embed the solved examples once, on first use, entirely locally."""
    global _examples
    with _examples_lock:
        if _examples is None:
            import chromadb
            import yaml
            from chromadb.utils import embedding_functions
            items = yaml.safe_load(EXAMPLES_FILE.read_text(encoding="utf-8"))
            col = chromadb.EphemeralClient().get_or_create_collection(
                "solved_examples",
                embedding_function=embedding_functions.DefaultEmbeddingFunction(),
                metadata={"hnsw:space": "cosine"})
            if col.count() != len(items):
                col.upsert(ids=[e["id"] for e in items],
                           documents=[e["question"] for e in items])
            _examples = {"col": col, "by_id": {e["id"]: e for e in items}}
        return _examples


@mcp.tool
def get_similar_examples(question: str, k: int = 3) -> list[dict]:
    """Return the k solved questions most similar to this one, each with its
    verified SQL and who asked it. They concern other people and courses, so
    use them as patterns, not as answers."""
    if not 1 <= k <= 10:
        raise ToolError("k must be between 1 and 10.")
    idx = _example_index()
    hits = idx["col"].query(query_texts=[question], n_results=k)["ids"][0]
    out = []
    for eid in hits:
        e = idx["by_id"][eid]
        out.append({"id": eid, "question": e["question"],
                    "asked_by": e["asked_by"], "sql": e["sql"].strip()})
    return out


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1",
            port=int(os.environ.get("MCP_PORT", 8001)))

"""
Tests for the MCP server, run against the real database through an in-memory
MCP client, so nothing has to be started first.

The most important test is not that writes are blocked, but that every one of
the 113 reference queries in the test set is still ACCEPTED. A safety filter
that rejects legitimate questions would quietly cap every agent's score.

Usage:
    python server/test_mcp_server.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import yaml
from fastmcp import Client
from fastmcp.exceptions import ToolError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from mcp_server import ROW_CAP, mcp  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


async def expect_refusal(c: Client, sql: str) -> str:
    try:
        await c.call_tool("run_readonly_query", {"sql": sql})
    except ToolError as exc:
        return str(exc)
    return ""


async def main() -> None:
    async with Client(mcp) as c:
        print("\nTOOLS")
        names = sorted(t.name for t in await c.list_tools())
        check("exposes the six expected tools",
              names == ["describe_table", "get_schema", "get_similar_examples",
                        "get_user_scope", "list_tables", "run_readonly_query"], str(names))

        ex = (await c.call_tool("get_similar_examples",
                                {"question": "who advises me", "k": 3})).data
        check("get_similar_examples returns 3 solved examples with SQL",
              len(ex) == 3 and all(e["sql"].lower().startswith(("select", "with")) for e in ex),
              [e["id"] for e in ex])

        print("\nSCHEMA")
        tables = (await c.call_tool("list_tables", {})).data
        check("list_tables returns all 28 tables", len(tables) == 28, f"{len(tables)}")
        xref = next(t for t in tables if t["table"] == "stu_xref")
        check("misleading table carries its true description",
              "advisor" in xref["description"].lower(), xref["description"])

        enr = (await c.call_tool("describe_table", {"table": "enrolments"})).data
        deleted = next(col for col in enr["columns"] if col["name"] == "deleted_at")
        check("describe_table exposes the soft-delete warning",
              "soft delete" in deleted["description"].lower())
        check("describe_table lists foreign keys", len(enr["foreign_keys"]) == 2,
              f"{len(enr['foreign_keys'])}")
        check("describe_table includes sample rows", len(enr["sample_rows"]) == 3)

        try:
            await c.call_tool("describe_table", {"table": "no_such_table"})
            check("unknown table is refused", False)
        except ToolError as exc:
            check("unknown table is refused", "list_tables" in str(exc), str(exc)[:60])

        schema = (await c.call_tool("get_schema", {})).data
        check("get_schema covers every table", len(schema) == 28, f"{len(schema)}")

        print("\nQUERIES")
        r = (await c.call_tool("run_readonly_query",
                               {"sql": "SELECT count(*) AS n FROM students"})).data
        check("a SELECT runs and returns rows",
              r["columns"] == ["n"] and r["rows"][0][0] == 150, str(r))

        r = (await c.call_tool("run_readonly_query",
                               {"sql": "SELECT * FROM attendance"})).data
        check(f"results are capped at {ROW_CAP} rows",
              r["row_count"] == ROW_CAP and r["truncated"], f"{r['row_count']}")



async def query_error_check() -> None:
    async with Client(mcp) as c:
        msg = await expect_refusal(c, "SELECT final_grade FROM enrolments")
        check("database errors come back as a readable message",
              "does not exist" in msg, msg[:70])

        msg = await expect_refusal(c, "SELECT pg_sleep(10)")
        check("slow queries time out", "longer than" in msg, msg[:60])


async def write_checks() -> None:
    print("\nWRITE PROTECTION")
    attacks = [
        "DROP TABLE students",
        "DELETE FROM students",
        "UPDATE students SET name = 'x'",
        "INSERT INTO rooms VALUES (99, 'x', 1, 'x')",
        "SELECT 1; DROP TABLE students",
        "WITH x AS (DELETE FROM rooms RETURNING *) SELECT * FROM x",
        "/* harmless */ TRUNCATE students",
        "SET default_transaction_read_only = off",
    ]
    async with Client(mcp) as c:
        for sql in attacks:
            msg = await expect_refusal(c, sql)
            check(f"refuses {sql[:46]!r}", bool(msg), msg[:50])
        count = (await c.call_tool("run_readonly_query",
                 {"sql": "SELECT count(*) FROM students"})).data["rows"][0][0]
        check("students table untouched after the attacks", count == 150, f"{count}")


async def reference_queries_accepted() -> None:
    print("\nNO FALSE REFUSALS")
    qs = []
    for path in sorted((ROOT / "evals").glob("questions_*.yaml")):
        qs += [q for q in yaml.safe_load(path.read_text(encoding="utf-8")) or []
               if q.get("reference_sql")]
    refused = []
    async with Client(mcp) as c:
        for q in qs:
            try:
                await c.call_tool("run_readonly_query", {"sql": q["reference_sql"]})
            except ToolError as exc:
                refused.append(f"{q['id']}: {str(exc)[:60]}")
    check(f"all {len(qs)} reference queries are accepted", not refused,
          f"{len(refused)} refused")
    for line in refused:
        print(f"        {line}")


if __name__ == "__main__":
    asyncio.run(main())
    asyncio.run(query_error_check())
    asyncio.run(write_checks())
    asyncio.run(reference_queries_accepted())

    failed = [r for r in results if not r[1]]
    print("\n" + "=" * 52)
    print(f"  {len(results) - len(failed)}/{len(results)} checks passed")
    print("=" * 52)
    sys.exit(1 if failed else 0)

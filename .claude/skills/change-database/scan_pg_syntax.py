"""List PostgreSQL-only SQL that must be rewritten before switching databases.

Scans the worked examples, the test-set answer keys and the Python code, and
prints each file with the constructs it uses and where. Read-only: it changes
nothing.

Run from the repo root:
    venv/Scripts/python .claude/skills/change-database/scan_pg_syntax.py
"""

import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

PATTERNS = {
    "DISTINCT ON": r"\bDISTINCT\s+ON\b",
    "FILTER (WHERE)": r"\bFILTER\s*\(\s*WHERE\b",
    "::type cast": r"::\s*[a-z_]+",
    "ILIKE": r"\bILIKE\b",
    "LIMIT/OFFSET": r"\bLIMIT\s+\d+|\bOFFSET\s+\d+",
    "|| concat": r"\|\|",
    "NULLS FIRST/LAST": r"\bNULLS\s+(FIRST|LAST)\b",
    "date_trunc/date_part": r"\bdate_(trunc|part)\s*\(",
    "EXTRACT": r"\bEXTRACT\s*\(",
    "INTERVAL": r"\bINTERVAL\s+'",
    "string_agg/array_agg": r"\b(string_agg|array_agg)\s*\(",
    "generate_series": r"\bgenerate_series\s*\(",
    "RETURNING": r"\bRETURNING\b",
    "boolean literal": r"\b(TRUE|FALSE)\b",
    "pg_catalog": r"\bpg_(class|attribute|constraint|namespace|catalog|get_\w+)\b",
    "SET LOCAL / set_config": r"\bSET\s+LOCAL\b|\bset_config\b|current_setting",
    "statement_timeout": r"\bstatement_timeout\b",
    "psycopg": r"\bpsycopg\b",
}

TARGETS = (
    ["retrieval/examples.yaml"]
    + sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "evals").glob("questions_*.yaml"))
    + ["server/mcp_server.py", "evals/scorer.py", "evals/verify.py",
       "demo/app.py", "db/generate.py", "db/schema.sql", "db/rls.sql"]
)


def main() -> None:
    grand = defaultdict(int)
    for rel in TARGETS:
        path = ROOT / rel
        if not path.exists():
            continue
        hits = defaultdict(list)
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name, pat in PATTERNS.items():
                if re.search(pat, line, re.IGNORECASE):
                    hits[name].append(n)
        if not hits:
            continue
        print(f"\n{rel}")
        for name, lines in sorted(hits.items(), key=lambda kv: -len(kv[1])):
            grand[name] += len(lines)
            shown = ", ".join(map(str, lines[:8])) + (" ..." if len(lines) > 8 else "")
            print(f"  {name:<24} {len(lines):>3}  lines {shown}")
    print("\nTotal by construct:")
    for name, count in sorted(grand.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<24} {count:>3}")


if __name__ == "__main__":
    main()

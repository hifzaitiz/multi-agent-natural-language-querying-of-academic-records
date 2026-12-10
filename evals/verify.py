"""
Run every reference query in the test set and show what it returns.

A reference query that is wrong is worse than one that is missing: it silently
marks correct agent answers as failures. So none of them is trusted until it
has been executed and the result looked at.

The script also flags queries whose result does not match the scenario they
claim — a question labelled zero_results that returns rows, or one labelled
one_result that returns several.

Usage:
    python evals/verify.py                      # every questions_*.yaml
    python evals/verify.py evals/questions_01_lookups.yaml
    python evals/verify.py --full               # print all rows, not a sample
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import psycopg
    import yaml
except ImportError:
    sys.exit("Missing packages. Run: pip install -r requirements.txt")

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://academic:academic@localhost:5433/academic"
)
EVALS = Path(__file__).resolve().parent
MAX_ROWS_SHOWN = 4
MAX_CELL = 34


def load(paths: list[Path]) -> list[dict]:
    questions: list[dict] = []
    for path in paths:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        for q in loaded:
            q["_file"] = path.name
        # clarify/refuse/access questions have no reference query to run
        questions.extend(q for q in loaded if q.get("reference_sql"))
    return questions


def discrimination(q: dict) -> tuple[bool, str]:
    """
    Would the scorer mark the naive query wrong? Judged by the scorer itself,
    answer columns and number precision included, so a question cannot look
    sharp only because of a column the scorer ignores.
    """
    import scorer
    ref = {k: q[k] for k in ("reference_sql", "answer_columns") if k in q}
    out = {"action": "answer", "sql": q["naive_sql"], "answer": ""}
    r = scorer.execution_match({}, out, ref)
    if r["score"] == 1:
        return False, "naive query is marked CORRECT - this question catches nothing"
    return True, r["comment"]


def scenario_ok(scenario: str | None, rows: list) -> str | None:
    """Return a warning if the row count contradicts the declared scenario."""
    n = len(rows)
    if scenario == "zero_results" and n != 0:
        return f"declared zero_results but returned {n}"
    if scenario == "one_result" and n != 1:
        return f"declared one_result but returned {n}"
    if scenario == "many_results" and n < 2:
        return f"declared many_results but returned {n}"
    return None


def show(rows: list, columns: list[str], full: bool) -> None:
    if not rows:
        print("      (no rows)")
        return
    print("      " + " | ".join(columns))
    shown = rows if full else rows[:MAX_ROWS_SHOWN]
    for row in shown:
        cells = []
        for value in row:
            text = "NULL" if value is None else str(value)
            cells.append(text if len(text) <= MAX_CELL else text[:MAX_CELL - 1] + "…")
        print("      " + " | ".join(cells))
    if not full and len(rows) > MAX_ROWS_SHOWN:
        print(f"      … {len(rows) - MAX_ROWS_SHOWN} more")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="question files to verify")
    parser.add_argument("--full", action="store_true",
                        help="print every row instead of a sample")
    args = parser.parse_args()

    paths = ([Path(f) for f in args.files] if args.files
             else sorted(EVALS.glob("questions_*.yaml")))
    if not paths:
        sys.exit("No question files found.")

    questions = load(paths)
    print(f"Verifying {len(questions)} reference queries "
          f"from {len(paths)} file(s)\n")

    failures: list[tuple[str, str]] = []
    warnings: list[tuple[str, str]] = []

    with psycopg.connect(DSN) as conn:
        for q in questions:
            qid = q.get("id", "?")
            print(f"  {qid}  [{q.get('role','?')}]  {q['question']}")

            try:
                with conn.cursor() as cur:
                    cur.execute(q["reference_sql"])
                    rows = cur.fetchall()
                    columns = [d.name for d in cur.description]
            except Exception as exc:
                conn.rollback()
                first = str(exc).strip().splitlines()[0]
                print(f"      ERROR: {first}\n")
                failures.append((qid, first))
                continue

            warning = scenario_ok(q.get("scenario"), rows)
            if warning:
                print(f"      WARNING: {warning}")
                warnings.append((qid, warning))

            print(f"      {len(rows)} row(s)")
            show(rows, columns, args.full)

            # A question is only a test if a plausible wrong query fails it.
            if q.get("naive_sql"):
                sharp, detail = discrimination(q)
                if sharp:
                    print(f"      DISCRIMINATES: {detail}")
                else:
                    print(f"      WEAK: {detail}")
                    warnings.append((qid, "naive query gives same answer"))
            print()

    total = len(questions)
    print("=" * 62)
    print(f"  {total - len(failures)}/{total} queries ran successfully")
    if failures:
        print(f"  {len(failures)} failed:")
        for qid, msg in failures:
            print(f"      {qid}: {msg}")
    if warnings:
        print(f"  {len(warnings)} scenario mismatch(es):")
        for qid, msg in warnings:
            print(f"      {qid}: {msg}")
    if not failures and not warnings:
        print("  no errors, no scenario mismatches")
    print("=" * 62)
    print("\nThese results still need a human to read them. A query that runs "
          "is not the same as a query that is correct.")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

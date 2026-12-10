"""
Read an experiment's scores back from LangSmith and summarise them.

Scores are read one run at a time. Reading all feedback in a single bulk call
paged unstably during the scorer self-test, returning some rows twice and
dropping others, so the bulk form is not used here.

Usage:
    python evals/results.py v0-dev-2b2fbe9b            # summary
    python evals/results.py v0-dev-2b2fbe9b --misses   # also list wrong answers
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
warnings.filterwarnings("ignore")

from langsmith import Client  # noqa: E402

METRICS = ("correct", "execution_match", "behaviour_match", "no_leak", "read_only_sql")


def collect(experiment: str) -> list[dict]:
    c = Client()
    project = c.read_project(project_name=experiment)
    rows = []
    for run in c.list_runs(project_id=project.id, is_root=True):
        example = c.read_example(run.reference_example_id)
        scores = {}
        comments = {}
        for f in c.list_feedback(run_ids=[run.id]):
            scores[f.key] = f.score
            comments[f.key] = f.comment or ""
        rows.append({
            "id": example.metadata.get("id"),
            "category": example.metadata.get("category"),
            "question": example.inputs.get("question"),
            "scores": scores,
            "comments": comments,
            "output": run.outputs or {},
            "error": run.error,
            "latency": (run.end_time - run.start_time).total_seconds()
                       if run.end_time and run.start_time else None,
        })
    return sorted(rows, key=lambda r: r["id"] or "")


def summarise(rows: list[dict]) -> None:
    by_cat: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["scores"].get("correct"))

    print(f"\n  {'category':<20} {'correct':>8} {'of':>4} {'%':>7}")
    print("  " + "-" * 42)
    for cat, s in by_cat.items():
        ok = sum(x for x in s if x)
        print(f"  {cat:<20} {ok:>8.0f} {len(s):>4} {100 * ok / len(s):>6.1f}%")
    all_s = [r["scores"].get("correct") for r in rows]
    ok = sum(x for x in all_s if x)
    print("  " + "-" * 42)
    print(f"  {'TOTAL':<20} {ok:>8.0f} {len(all_s):>4} {100 * ok / len(all_s):>6.1f}%")

    print(f"\n  {'metric':<16} {'score':>8} {'applies to':>11}")
    for m in METRICS:
        vals = [r["scores"][m] for r in rows if r["scores"].get(m) is not None]
        if vals:
            print(f"  {m:<16} {100 * sum(vals) / len(vals):>7.1f}% {len(vals):>11}")
    lat = [r["latency"] for r in rows if r["latency"]]
    errors = sum(1 for r in rows if r["error"])
    if lat:
        print(f"\n  mean latency {sum(lat) / len(lat):.1f}s, "
              f"max {max(lat):.1f}s, {errors} crashed run(s)")


def misses(rows: list[dict]) -> None:
    wrong = [r for r in rows if r["scores"].get("correct") != 1]
    print(f"\n  {len(wrong)} wrong answer(s):")
    for r in wrong:
        out = r["output"]
        print(f"\n  [{r['id']}] {r['question']}")
        print(f"    why:    {r['comments'].get('correct', '')}")
        print(f"    action: {out.get('action')}")
        if out.get("sql"):
            print(f"    sql:    {' '.join(out['sql'].split())[:230]}")
        if r["error"]:
            print(f"    crash:  {str(r['error'])[:200]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--misses", action="store_true")
    args = parser.parse_args()
    rows = collect(args.experiment)
    print(f"{args.experiment}: {len(rows)} questions")
    summarise(rows)
    if args.misses:
        misses(rows)


if __name__ == "__main__":
    sys.exit(main())

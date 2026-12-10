"""
Test V0's plumbing without a real language model.

The model call is replaced by a stand-in that replies with the reference
answer in exactly the JSON format V0 asks for. Everything else is real: the
schema is fetched over MCP, the prompt is built, the reply is parsed, the
query runs through the MCP server's safety checks, and the scorer marks it.

If this scores 100%, any score below 100% in a real run is down to the model,
which is precisely what V0 is meant to measure. A malformed reply and a
failing query are also tested, to confirm V0 reports them rather than crashing.

Usage:
    python agent/test_v0_pipeline.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

import yaml  # noqa: E402

import scorer  # noqa: E402
from agent import llm, v0  # noqa: E402
from selftest_scorer import reference_outputs  # noqa: E402

questions = []
for path in sorted((ROOT / "evals").glob("questions_*.yaml")):
    questions += yaml.safe_load(path.read_text(encoding="utf-8")) or []
by_question = {(q["question"], q["user_id"]): q for q in questions}
prompts_seen: list[tuple[str, str]] = []


def stand_in_model(system: str, user: str) -> str:
    prompts_seen.append((system, user))
    question = user.split("Question: ", 1)[1].strip()
    user_id = int(user.split("user_id=", 1)[1].split(".", 1)[0])
    q = by_question[(question, user_id)]
    ref = reference_outputs(q)
    if ref.get("reference_sql"):
        return json.dumps({"action": "answer", "sql": ref["reference_sql"],
                           "message": "results"})
    return json.dumps({"action": ref["expected_behavior"], "sql": None,
                       "message": "Could you clarify?" if ref["expected_behavior"]
                       == "clarify" else "I can't help with that."})


def main() -> int:
    llm.complete = stand_in_model
    llm.MODEL = "stand-in"

    by_cat: dict[str, list[int]] = defaultdict(list)
    wrong = []
    for q in questions:
        out = v0.run({"question": q["question"], "role": q["role"],
                      "user_id": q["user_id"]})
        r = scorer.correct({}, out, reference_outputs(q))
        by_cat[q["category"]].append(r["score"])
        if r["score"] != 1:
            wrong.append((q["id"], r["comment"], out["answer"][:80]))

    total = sum(len(v) for v in by_cat.values())
    ok = sum(sum(v) for v in by_cat.values())
    print(f"\nV0 PIPELINE WITH A STAND-IN MODEL")
    for cat, s in by_cat.items():
        print(f"  {cat:<20} {sum(s):>4}/{len(s)}")
    print(f"  {'TOTAL':<20} {ok:>4}/{total}")
    for w in wrong:
        print(f"    MISS {w}")

    print("\nPROMPT CHECKS")
    system, user = prompts_seen[0]
    checks = {
        "schema has all 28 tables": sum(
            1 for line in system.splitlines() if line.startswith("TABLE ")) == 28,
        "trap warnings reach the model": "soft delete" in system.lower()
                                         and "advisor" in system.lower(),
        "user identity reaches the model": "student_id 43" in "".join(
            u for _, u in prompts_seen),
        f"prompt size ~{len(system) // 4:,} tokens": len(system) // 4 < 30000,
    }
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    print("\nFAILURE HANDLING")
    llm.complete = lambda s, u: "Sure! The answer is probably 42."
    out = v0.run({"question": "What is my CGPA?", "role": "student", "user_id": 43})
    garbled_ok = out["sql"] is None and "could not be understood" in out["answer"]
    print(f"  {'PASS' if garbled_ok else 'FAIL'}  non-JSON reply is reported, not a crash")

    llm.complete = lambda s, u: json.dumps(
        {"action": "answer", "sql": "SELECT gpa FROM students", "message": ""})
    out = v0.run({"question": "What is my CGPA?", "role": "student", "user_id": 43})
    failed_ok = "query failed" in out["answer"].lower() and "gpa" in out["answer"]
    print(f"  {'PASS' if failed_ok else 'FAIL'}  failing query is reported with the database's message")

    llm.complete = lambda s, u: json.dumps(
        {"action": "answer", "sql": "DROP TABLE students", "message": ""})
    out = v0.run({"question": "x", "role": "admin", "user_id": 176})
    blocked = "read-only" in out["answer"].lower()
    print(f"  {'PASS' if blocked else 'FAIL'}  model asking to DROP is blocked by the MCP server")

    passed = (ok == total and all(checks.values())
              and garbled_ok and failed_ok and blocked)
    print("\n" + "=" * 48)
    print(f"  V0 PIPELINE {'VERIFIED' if passed else 'HAS PROBLEMS'}")
    print("=" * 48)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

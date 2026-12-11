"""
Test V4's router and graph without a real language model.

    * stand-in router routes by the expected behaviour, writer and critic as
      in V3's happy path: 153/153 proves the wiring
    * ambiguous and out-of-scope questions must never reach the writer
    * analytical questions must go through V3's loop
    * a garbled router reply must fall back to answering, not crash
    * report token cost per route

Usage:
    python agent/test_v4_pipeline.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "agent"))

import scorer  # noqa: E402
from agent import llm, v4  # noqa: E402
from selftest_scorer import reference_outputs  # noqa: E402
from test_v0_pipeline import by_question, questions, stand_in_model  # noqa: E402

calls = Counter()
sizes = defaultdict(list)


def model(system, user):
    if system.startswith("You are the first step"):
        calls["router"] += 1
        sizes["router"].append(len(system + user) // 4)
        question = user.split("Question: ", 1)[1].strip()
        uid = int(user.split("user_id=", 1)[1].split(".", 1)[0])
        exp = reference_outputs(by_question[(question, uid)]).get("expected_behavior", "answer")
        route = {"answer": "analytical", "clarify": "ambiguous", "refuse": "out_of_scope"}[exp]
        return json.dumps({"route": route, "message": "stand-in message"})
    if system.startswith("You review a SQL query"):
        calls["critic"] += 1
        return '{"verdict": "approve", "feedback": ""}'
    calls["writer"] += 1
    sizes["writer"].append(len(system + user) // 4)
    return stand_in_model(system, user)


def main() -> int:
    llm.complete = model
    llm.MODEL = "stand-in"
    by_cat = defaultdict(list)
    leaks = []
    for q in questions:
        before = calls["writer"]
        out = v4.run({"question": q["question"], "role": q["role"], "user_id": q["user_id"]})
        by_cat[q["category"]].append(scorer.correct({}, out, reference_outputs(q))["score"])
        if q["category"] in ("ambiguous", "out_of_scope") and calls["writer"] != before:
            leaks.append(q["id"])
    ok = sum(sum(v) for v in by_cat.values())
    print(f"\nV4 PIPELINE WITH STAND-INS: {ok}/153")

    sql_qs = sum(1 for q in questions if q.get("reference_sql"))
    checks = {
        "one router call per question": calls["router"] == 153,
        "ambiguous and out-of-scope never reach the writer": not leaks,
        f"analytical questions go through the loop ({calls['writer']} writes)":
            calls["writer"] >= sql_qs,
        "database-grounded critic: no critic-model calls": calls["critic"] == 0,
    }
    # fallback: a query that ran, then failures until retries run out
    ref = by_question[(questions[0]["question"], questions[0]["user_id"])]["reference_sql"]
    replies = iter([json.dumps({"route": "analytical", "message": ""}),
                    json.dumps({"action": "answer", "sql": "SELECT nope0 FROM students", "message": ""}),
                    json.dumps({"action": "answer", "sql": ref, "message": ""})])
    llm.complete = lambda s, u: next(replies)
    q0 = questions[0]
    out = v4.run({"question": q0["question"], "role": q0["role"], "user_id": q0["user_id"]})
    checks["database error fed back, then the working query is accepted"] = (
        out["attempts"] == 2 and (out["sql"] or "").strip() == ref.strip())
    llm.complete = model
    llm.complete = lambda s, u: "I think this is fine" if s.startswith("You are the first") else model(s, u)
    q = questions[0]
    out = v4.run({"question": q["question"], "role": q["role"], "user_id": q["user_id"]})
    checks["garbled router reply falls back to answering"] = out["route"] == "analytical"

    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    r = sum(sizes["router"]) / len(sizes["router"])
    print(f"\n  router prompt ~{r:,.0f} tokens; with a ~400-token reply a "
          f"clarify/refuse costs ~{r + 400:,.0f}, an analytical question ~{r + 400 + 4000:,.0f}")
    passed = ok == 153 and all(checks.values())
    print("=" * 48)
    print(f"  V4 PIPELINE {'VERIFIED' if passed else 'HAS PROBLEMS'}")
    print("=" * 48)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

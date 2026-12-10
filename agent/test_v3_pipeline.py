"""
Test V3's loop without a real language model, path by path.

A loop has more ways to fail than a single call, so each path through the
graph is driven deliberately with scripted stand-ins for the writer and the
critic, and the resulting trace is checked:

    happy path      reference answer, critic approves: 153/153, one write
    recovery        broken query first, the database error goes back, the
                    corrected query is approved
    critic catch    a query that runs but is wrong, the critic says revise,
                    the writer fixes it
    retry cap       the writer keeps failing: stops after MAX_RETRIES
    stands by       the writer returns the identical query: loop stops
    false alarm     the critic wrongly rejects a correct query; the writer
                    keeps it and the right answer survives

Usage:
    python agent/test_v3_pipeline.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "agent"))

import scorer  # noqa: E402
from agent import llm, v3  # noqa: E402
from selftest_scorer import reference_outputs  # noqa: E402
from test_v0_pipeline import questions, stand_in_model  # noqa: E402

GOOD = {q["id"]: q for q in questions}
results: list[tuple[str, bool, str]] = []
sizes = {"writer": [], "critic": []}


def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def is_critic(system: str) -> bool:
    return system.startswith("You review a SQL query")


def scripted(writer_replies: list[str], critic_replies: list[str]):
    """Replay fixed replies: writer and critic each consume their own list."""
    w, c = iter(writer_replies), iter(critic_replies)
    def model(system, user):
        if is_critic(system):
            sizes["critic"].append(len(system + user) // 4)
            return next(c, '{"verdict": "approve", "feedback": ""}')
        sizes["writer"].append(len(system + user) // 4)
        return next(w)
    return model


def sql_reply(sql):
    return json.dumps({"action": "answer", "sql": sql, "message": ""})


def run(qid):
    q = GOOD[qid]
    out = v3.run({"question": q["question"], "role": q["role"], "user_id": q["user_id"]})
    return out, scorer.correct({}, out, reference_outputs(q))["score"]


def main() -> int:
    llm.MODEL = "stand-in"

    # 1. happy path over all 153 questions
    def happy(system, user):
        if is_critic(system):
            sizes["critic"].append(len(system + user) // 4)
            return '{"verdict": "approve", "feedback": ""}'
        sizes["writer"].append(len(system + user) // 4)
        return stand_in_model(system, user)
    llm.complete = happy
    by_cat, attempts = defaultdict(list), []
    for q in questions:
        out = v3.run({"question": q["question"], "role": q["role"], "user_id": q["user_id"]})
        by_cat[q["category"]].append(scorer.correct({}, out, reference_outputs(q))["score"])
        attempts.append(out["attempts"])
    ok = sum(sum(v) for v in by_cat.values())
    print("\nPATHS THROUGH THE LOOP")
    check("happy path: 153/153 with one write each",
          ok == 153 and set(attempts) == {1}, f"{ok}/153, attempts {sorted(set(attempts))}")

    ref = GOOD["L01"]["reference_sql"]

    # 2. recovery from a database error
    llm.complete = scripted([sql_reply("SELECT gpa FROM students"), sql_reply(ref)], [])
    out, score = run("L01")
    t = out["trace"]
    check("recovery: database error is fed back and the fix is approved",
          score == 1 and out["attempts"] == 2 and t[0]["critic"] == "database"
          and "gpa" in t[0]["feedback"], f"attempts={out['attempts']}, first feedback: {t[0]['feedback'][:55]}")

    # 3. critic catches a query that runs but is wrong
    wrong = "SELECT cgpa FROM semester_results WHERE student_id = 43 ORDER BY semester_id ASC LIMIT 1"
    llm.complete = scripted([sql_reply(wrong), sql_reply(ref)],
                            ['{"verdict": "revise", "feedback": "That is the earliest CGPA, not the latest."}'])
    out, score = run("L01")
    check("critic catch: a wrong-but-valid query is revised and fixed",
          score == 1 and out["attempts"] == 2 and out["trace"][0]["critic"] == "model",
          f"attempts={out['attempts']}, verdicts={[e['verdict'] for e in out['trace']]}")

    # 4. retry cap: always a different broken query
    llm.complete = scripted([sql_reply(f"SELECT nope{i} FROM students") for i in range(10)], [])
    out, score = run("L01")
    check(f"retry cap: stops after {1 + v3.MAX_RETRIES} queries",
          out["attempts"] == 1 + v3.MAX_RETRIES and score == 0, f"attempts={out['attempts']}")

    # 5. writer stands by its query: identical resubmission stops the loop
    llm.complete = scripted([sql_reply("SELECT nope FROM students")] * 5, [])
    out, score = run("L01")
    check("stands by: identical query after feedback ends the loop",
          out["attempts"] == 2, f"attempts={out['attempts']}")

    # 6. false alarm: critic rejects a correct query, writer keeps it
    llm.complete = scripted([sql_reply(ref), sql_reply(ref)],
                            ['{"verdict": "revise", "feedback": "Should exclude withdrawn courses."}'])
    out, score = run("L01")
    check("false alarm: a wrongly rejected correct query survives",
          score == 1 and out["attempts"] == 2, f"attempts={out['attempts']}")

    # 7. clarify passes straight through with no query
    llm.complete = scripted([json.dumps({"action": "clarify", "sql": None,
                                         "message": "Which semester?"})], [])
    out, _ = run("L01")
    check("clarify skips the loop", out["action"] == "clarify" and out["attempts"] == 1
          and not out["trace"])

    print("\nCOST PER QUESTION (prompt tokens, approx.)")
    w = sum(sizes["writer"]) / len(sizes["writer"])
    c = sum(sizes["critic"]) / len(sizes["critic"])
    print(f"  writer ~{w:,.0f}   critic ~{c:,.0f}   "
          f"first-try total with ~550-token replies: ~{w + c + 1100:,.0f}")

    failed = [r for r in results if not r[1]]
    print("=" * 52)
    print(f"  V3 LOOP {'VERIFIED' if not failed else 'HAS PROBLEMS'}  "
          f"({len(results) - len(failed)}/{len(results)} paths)")
    print("=" * 52)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

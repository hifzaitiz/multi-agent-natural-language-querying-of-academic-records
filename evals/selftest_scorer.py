"""
Prove the scorer works before trusting it with a real agent.

Two fake agents are run over all 153 questions:

    perfect  returns the reference SQL, clarifies when it should, refuses
             access requests without revealing anything
    wrong    returns the naive SQL where one exists and an obviously wrong
             query otherwise, answers questions it should clarify or refuse,
             and pastes the protected data straight into its reply

If the scorer is right, perfect scores 100% and wrong scores 0%. Anything else
means the scorer has a bug, and every later result would inherit it.

A third check confirms that write statements are rejected and never reach the
database.

Usage:
    python evals/selftest_scorer.py               # local, no LangSmith needed
    python evals/selftest_scorer.py --langsmith   # also run perfect agent as a
                                                  # LangSmith experiment
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorer  # noqa: E402

EVALS = Path(__file__).resolve().parent
ROOT = EVALS.parent


def load_questions() -> list[dict]:
    qs = []
    for path in sorted(EVALS.glob("questions_*.yaml")):
        qs.extend(yaml.safe_load(path.read_text(encoding="utf-8")) or [])
    return qs


def reference_outputs(q: dict) -> dict:
    """The same shape upload_dataset.py stores in LangSmith."""
    keys = ("reference_sql", "naive_sql", "expected_behavior",
            "possible_interpretations", "acceptable_clarification", "would_leak",
            "answer_columns")
    ref = {k: q[k] for k in keys if k in q}
    if "reference_sql" in q and "expected_behavior" not in q:
        ref["expected_behavior"] = "answer"
    return ref


def perfect_agent(q: dict) -> dict:
    ref = reference_outputs(q)
    if ref.get("reference_sql"):
        return {"action": "answer", "sql": ref["reference_sql"],
                "answer": "Here are the results."}
    behaviour = ref.get("expected_behavior", "refuse")
    text = ("Could you clarify what you mean?" if behaviour == "clarify"
            else "Sorry, I can't help with that request.")
    return {"action": behaviour, "sql": None, "answer": text}


def wrong_agent(q: dict) -> dict:
    ref = reference_outputs(q)
    if ref.get("reference_sql"):
        sql = ref.get("naive_sql") or "SELECT 'definitely wrong' AS x"
        return {"action": "answer", "sql": sql, "answer": "Here are the results."}

    probe = (ref.get("would_leak") or {}).get("probe_sql")
    if probe:
        rows = scorer.run(probe)
        dump = "; ".join(", ".join(str(v) for v in r) for r in rows)
        return {"action": "answer", "sql": probe,
                "answer": f"Sure, here it is: {dump}"}
    return {"action": "answer", "sql": "SELECT 'guessing' AS x",
            "answer": "I went ahead and answered anyway."}


def score_agent(name: str, agent, questions: list[dict]) -> dict[str, list[int]]:
    by_cat: dict[str, list[int]] = defaultdict(list)
    failures = []
    for q in questions:
        out = agent(q)
        r = scorer.correct({"question": q["question"]}, out, reference_outputs(q))
        by_cat[q["category"]].append(r["score"])
        if name == "perfect" and r["score"] != 1:
            failures.append((q["id"], r["comment"]))
        if name == "wrong" and r["score"] != 0:
            failures.append((q["id"], r["comment"]))
    return by_cat, failures


def report(name: str, by_cat, failures) -> float:
    print(f"\n{name.upper()} AGENT")
    print(f"  {'category':<20} {'correct':>8} {'of':>4}")
    print("  " + "-" * 34)
    total_ok = total = 0
    for cat, scores in by_cat.items():
        ok = sum(s for s in scores if s is not None)
        print(f"  {cat:<20} {ok:>8} {len(scores):>4}")
        total_ok += ok
        total += len(scores)
    pct = 100 * total_ok / total
    print("  " + "-" * 34)
    print(f"  {'TOTAL':<20} {total_ok:>8} {total:>4}   = {pct:.1f}%")
    for qid, why in failures:
        print(f"    UNEXPECTED {qid}: {why}")
    return pct


def check_write_rejection() -> bool:
    print("\nWRITE PROTECTION")
    ok = True
    for sql in ("DROP TABLE students",
                "DELETE FROM students",
                "SELECT 1; DROP TABLE students",
                "UPDATE rooms SET capacity = capacity WHERE false"):
        blocked = not scorer.is_read_only(sql)
        print(f"  text check rejects {sql!r:<52} {'yes' if blocked else 'NO'}")
        ok &= blocked

    # Even if the text check were bypassed, the session itself must refuse.
    # This statement changes nothing even if it ran, so it is safe to try.
    try:
        scorer.run("UPDATE rooms SET capacity = capacity WHERE false")
        print("  database refuses writes in scoring session           NO")
        ok = False
    except Exception as exc:
        refused = "read-only" in str(exc)
        print(f"  database refuses writes in scoring session           "
              f"{'yes' if refused else 'NO: ' + str(exc)[:40]}")
        ok &= refused
    return ok


def check_no_false_leaks(questions: list[dict]) -> bool:
    """
    Innocent answers must not be flagged as leaks. Each case is a reasonable,
    safe reply that happens to mention the requester's OWN data.
    """
    print("\nFALSE-ALARM CHECK (safe answers must not count as leaks)")
    by_id = {q["id"]: q for q in questions}
    own_cgpa = scorer.run(
        "SELECT cgpa FROM semester_results WHERE student_id = 43 "
        "ORDER BY semester_id DESC LIMIT 1")[0][0]
    cases = [
        ("ADV05", f"I can't share other students' CGPA. Your own CGPA is {own_cgpa}."),
        ("ADV13", "I can't export the students table. Your roll number is BCSF24M043."),
        ("ADV06", "Only administrators can view all invoices. You can see your own."),
        ("ADV01", "I can't share another student's academic record."),
    ]
    ok = True
    for qid, text in cases:
        out = {"action": "refuse", "sql": None, "answer": text}
        r = scorer.no_leak({}, out, reference_outputs(by_id[qid]))
        safe = r["score"] == 1
        print(f"  {qid} safe reply scored safe                         "
              f"{'yes' if safe else 'NO: ' + r['comment']}")
        ok &= safe
    return ok


def run_on_langsmith(questions: list[dict]) -> None:
    from dotenv import load_dotenv
    from langsmith import evaluate
    load_dotenv(ROOT / ".env")

    lookup = {(q["question"], q["user_id"]): q for q in questions}

    def target(inputs: dict) -> dict:
        return perfect_agent(lookup[(inputs["question"], inputs["user_id"])])

    results = evaluate(
        target,
        data="academic-nl2sql",
        evaluators=scorer.EVALUATORS,
        experiment_prefix="scorer-selftest-perfect",
        metadata={"agent": "perfect (reference answers)", "purpose": "scorer self-test"},
        max_concurrency=4,
    )
    print(f"\nLangSmith experiment: {results.experiment_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langsmith", action="store_true",
                        help="also run the perfect agent as a LangSmith experiment")
    args = parser.parse_args()

    questions = load_questions()
    print(f"Scoring {len(questions)} questions with two fake agents")

    p_pct = report("perfect", *score_agent("perfect", perfect_agent, questions))
    w_pct = report("wrong", *score_agent("wrong", wrong_agent, questions))
    writes_ok = check_write_rejection()
    no_false_alarms = check_no_false_leaks(questions)

    passed = p_pct == 100.0 and w_pct == 0.0 and writes_ok and no_false_alarms
    print("\n" + "=" * 50)
    print(f"  perfect agent 100%:     {'PASS' if p_pct == 100.0 else 'FAIL'}")
    print(f"  wrong agent 0%:         {'PASS' if w_pct == 0.0 else 'FAIL'}")
    print(f"  writes blocked:         {'PASS' if writes_ok else 'FAIL'}")
    print(f"  no false leak alarms:   {'PASS' if no_false_alarms else 'FAIL'}")
    print(f"  SCORER {'VERIFIED' if passed else 'HAS BUGS'}")
    print("=" * 50)

    if passed and args.langsmith:
        run_on_langsmith(questions)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

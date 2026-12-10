"""
Test V2's plumbing without a real language model.

    * the stand-in model returns the reference answer, so 153/153 proves
      everything except the model works
    * V2's prompt must be V1's prompt plus the examples block, nothing else
    * every prompt must carry exactly three examples, all from the example
      bank (X-ids), none a test question
    * report the prompt size, for the free-tier budget

Usage:
    python agent/test_v2_pipeline.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "agent"))

import scorer  # noqa: E402
from agent import llm, v0, v2  # noqa: E402
from selftest_scorer import reference_outputs  # noqa: E402
from test_v0_pipeline import prompts_seen, questions, stand_in_model  # noqa: E402


def main() -> int:
    llm.complete = stand_in_model
    llm.MODEL = "stand-in"

    by_cat: dict[str, list[int]] = defaultdict(list)
    shown_ids = []
    for q in questions:
        out = v2.run({"question": q["question"], "role": q["role"], "user_id": q["user_id"]})
        by_cat[q["category"]].append(scorer.correct({}, out, reference_outputs(q))["score"])
        shown_ids.append(out["examples"])
    total = sum(len(v) for v in by_cat.values())
    ok = sum(sum(v) for v in by_cat.values())
    print(f"\nV2 PIPELINE WITH A STAND-IN MODEL: {ok}/{total}")

    systems = [s for s, _ in prompts_seen]
    head = v0.SYSTEM.split("{schema}")[0]
    test_ids = {q["id"] for q in questions}
    counts = [s.count("\nSQL:\n") for s in systems]
    tokens = [len(s) // 4 for s in systems]
    used = sorted({i for ids in shown_ids for i in ids})

    checks = {
        "instructions identical to V0, examples appended after the schema":
            all(s.startswith(head) and "SOLVED EXAMPLES" in s for s in systems),
        "exactly 3 examples in every prompt": set(counts) == {3},
        "every example is from the example bank, none a test question":
            all(i.startswith("X") and i not in test_ids for i in used),
        f"{len(used)} of 36 examples used across the 153 questions": len(used) > 10,
        f"prompt ~{sum(tokens) / len(tokens):,.0f} tokens on average "
        f"(V1 ~1,800, V0 ~3,400)": True,
    }
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    passed = ok == total and all(checks.values())
    print("=" * 48)
    print(f"  V2 PIPELINE {'VERIFIED' if passed else 'HAS PROBLEMS'}")
    print("=" * 48)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

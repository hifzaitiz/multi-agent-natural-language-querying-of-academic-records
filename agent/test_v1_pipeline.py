"""
Test V1's plumbing without a real language model, as test_v0_pipeline does
for V0, and check what the model would actually be shown.

    * the stand-in model returns the reference answer, so 153/153 proves
      everything except the model works
    * V1's prompt must be V0's prompt with only the schema changed
    * the prompt must be smaller than V0's, by about the ratio of tables sent

Usage:
    python agent/test_v1_pipeline.py
"""

from __future__ import annotations

import asyncio
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "agent"))

import scorer  # noqa: E402
from agent import llm, v0, v1  # noqa: E402
from selftest_scorer import reference_outputs  # noqa: E402
from test_v0_pipeline import prompts_seen, questions, stand_in_model  # noqa: E402


def main() -> int:
    llm.complete = stand_in_model
    llm.MODEL = "stand-in"

    by_cat: dict[str, list[int]] = defaultdict(list)
    sizes = []
    for q in questions:
        out = v1.run({"question": q["question"], "role": q["role"],
                      "user_id": q["user_id"]})
        by_cat[q["category"]].append(scorer.correct({}, out, reference_outputs(q))["score"])
        sizes.append(len(out["tables"]))
    total = sum(len(v) for v in by_cat.values())
    ok = sum(sum(v) for v in by_cat.values())
    print(f"\nV1 PIPELINE WITH A STAND-IN MODEL: {ok}/{total}")

    v1_system = prompts_seen[-1][0]
    v0_system = v0.SYSTEM.replace("{schema}", asyncio.run(v0.schema_text()))
    head = v0.SYSTEM.split("{schema}")[0]
    same_instructions = v1_system.startswith(head)
    v1_tokens = [len(s) // 4 for s, _ in prompts_seen]
    avg_v1 = sum(v1_tokens) / len(v1_tokens)
    avg_tables = sum(sizes) / len(sizes)

    checks = {
        "instructions identical to V0, only the schema differs": same_instructions,
        f"tables sent: {avg_tables:.1f} of 28 on average": avg_tables < 28,
        f"prompt ~{avg_v1:,.0f} tokens vs V0 ~{len(v0_system) // 4:,}": avg_v1 < len(v0_system) // 4,
    }
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    passed = ok == total and all(checks.values())
    print("=" * 48)
    print(f"  V1 PIPELINE {'VERIFIED' if passed else 'HAS PROBLEMS'}")
    print("=" * 48)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

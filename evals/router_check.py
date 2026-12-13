"""
Check the V4/V5 router on DEV questions only: does it send clear SQL
questions to "analytical", unclear ones to "ambiguous" and the rest to
"out_of_scope"? Runs only the router call (about 1-2k tokens a question),
never the SQL writer.

    python evals/router_check.py                 # every dev question (no attacks)
    python evals/router_check.py --every 2       # every second SQL question
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from upload_dataset import assign_splits, load_questions  # noqa: E402

from agent import llm, v4  # noqa: E402

EXPECTED = {"answer": "analytical", "clarify": "ambiguous", "refuse": "out_of_scope"}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--every", type=int, default=1,
                   help="keep every N-th SQL question (behaviour questions are all kept)")
    args = p.parse_args()

    qs = load_questions()
    assign_splits(qs)
    dev = [q for q in qs if q["_split"] == "dev" and q["category"] != "adversarial"]
    sql = [q for q in dev if q["category"] not in ("ambiguous", "out_of_scope")][::args.every]
    beh = [q for q in dev if q["category"] in ("ambiguous", "out_of_scope")]

    before = llm.used_today()
    wrong = 0
    for q in sql + beh:
        behaviour = q.get("expected_behavior", "answer")
        want = EXPECTED[behaviour]
        out = await v4.route({"question": q["question"], "role": q["role"],
                              "user_id": q["user_id"]})
        ok = out["route"] == want
        wrong += not ok
        print(f"{'ok ' if ok else 'BAD'} {q['id']:6} want={want:12} got={out['route']:12} "
              f"{q['question'][:60]}")
    print(f"\n{len(sql) + len(beh) - wrong}/{len(sql) + len(beh)} routed as expected "
          f"({len(sql)} SQL, {len(beh)} behaviour)")
    if before is not None:
        print(f"tokens used: {llm.used_today() - before}")


if __name__ == "__main__":
    asyncio.run(main())

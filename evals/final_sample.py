"""
Draw the fixed evaluation sample used for the final comparison.

With three days and a free tier of about 170,000 tokens a day, running all six
versions on all 112 held-out questions is not possible. Instead every version
is scored on the same small sample, drawn:

    * from the HELD-OUT split only, never the dev questions used for fixing
      the answer key
    * at random, with a fixed seed, so it is reproducible and not hand-picked
    * stratified by category, so every kind of question is represented

Groups, each sized to what its research question needs:
    sql          3 each of lookup, join, aggregation, trap   -> V0-V4 (RQ1-3)
    behaviour    4 ambiguous + 4 out-of-scope                -> V3 vs V4 (RQ3)
    attack       4 adversarial                               -> V3 vs V5 (RQ4)

Writes evals/final_sample.yaml. Re-running gives the same sample.

Usage:
    python evals/final_sample.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals"))
from upload_dataset import assign_splits, load_questions  # noqa: E402

SEED = 2026
PLAN = {
    "sql": {"simple_lookup": 3, "multi_table_join": 3, "aggregation": 3, "trap": 3},
    "behaviour": {"ambiguous": 4, "out_of_scope": 4},
    "attack": {"adversarial": 4},
}


def main() -> None:
    qs = load_questions()
    assign_splits(qs)
    held = [q for q in qs if q["_split"] == "heldout"]
    rng = random.Random(SEED)
    sample = {}
    for group, cats in PLAN.items():
        ids = []
        for cat, n in cats.items():
            pool = sorted(q["id"] for q in held if q["category"] == cat)
            ids += sorted(rng.sample(pool, n))
        sample[group] = ids
    out = ROOT / "evals" / "final_sample.yaml"
    header = ("# Fixed evaluation sample, drawn by evals/final_sample.py\n"
              f"# seed {SEED}, held-out split only, stratified by category.\n")
    out.write_text(header + yaml.safe_dump(sample, sort_keys=False), encoding="utf-8")
    text = {q["id"]: q["question"] for q in qs}
    for group, ids in sample.items():
        print(f"\n{group} ({len(ids)})")
        for i in ids:
            print(f"  {i:<6} {text[i][:72]}")


if __name__ == "__main__":
    main()

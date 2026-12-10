"""
Re-mark saved agent answers against the current answer key. No model calls.

An experiment's answers are saved to results/<experiment>.json. When the
answer key or the scorer is corrected, this re-marks those same answers
without asking the model again, so a fix costs zero tokens and the agent's
output is held fixed: any change in score comes from the key alone.

Prints every question whose mark changed, with the reason, so each change
can be checked by hand. A question whose wording changed since the run is
left out and listed, because an answer to the old wording cannot be judged
against the new one.

Usage:
    python evals/rescore.py results/v0-dev-abd42806.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals"))

import yaml  # noqa: E402

import scorer  # noqa: E402
from selftest_scorer import reference_outputs  # noqa: E402


def main(path: str) -> int:
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    key = {}
    for f in sorted((ROOT / "evals").glob("questions_*.yaml")):
        for q in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            key[q["id"]] = q

    by_cat: dict[str, list] = defaultdict(list)
    changes = []
    reworded = []
    for run in saved["runs"]:
        q = key[run["id"]]
        if run["question"].strip() != q["question"].strip():
            # the agent answered different wording; its answer cannot be
            # judged against the new question, so it must be asked again
            reworded.append((run["id"], run["question"], q["question"]))
            continue
        r = scorer.correct({}, run["output"], reference_outputs(q))
        before = run["original_scores"].get("correct")
        by_cat[run["category"]].append((before, r["score"]))
        if before != r["score"]:
            changes.append((run["id"], before, r["score"], r["comment"], q["question"]))

    print(f"{saved['experiment']}  ({saved['version']}, {saved['model']}, "
          f"{len(saved['runs'])} questions)\n")
    print(f"  {'category':<20} {'before':>7} {'after':>7} {'of':>4}")
    print("  " + "-" * 42)
    tb = ta = n = 0
    for cat, pairs in by_cat.items():
        b = sum(x or 0 for x, _ in pairs); a = sum(y or 0 for _, y in pairs)
        tb += b; ta += a; n += len(pairs)
        print(f"  {cat:<20} {b:>7.0f} {a:>7.0f} {len(pairs):>4}")
    print("  " + "-" * 42)
    print(f"  {'TOTAL':<20} {tb:>7.0f} {ta:>7.0f} {n:>4}   "
          f"{100 * tb / n:.1f}% -> {100 * ta / n:.1f}%")

    if reworded:
        print(f"\n  {len(reworded)} question(s) reworded since this run, left out above "
              f"and needing to be asked again:")
        for qid, was, now in reworded:
            print(f"    {qid:<5} was: {was}\n          now: {now}")

    print(f"\n  {len(changes)} mark(s) changed:")
    for qid, b, a, why, question in changes:
        arrow = "wrong -> RIGHT" if a == 1 else "right -> WRONG"
        print(f"    {qid:<5} {arrow:<15} {question[:52]:<52}  ({why})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

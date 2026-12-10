"""
Measure schema linking without spending a single model token.

Each SQL question's reference query names exactly the tables a correct answer
needs. Retrieval succeeds on a question when every one of those tables is
among the tables it hands to the model. That gives a hard, free number for
RQ1 before any model is called.

Settings are chosen on the dev split only and then reported on heldout, so
the configuration V1 uses was never tuned against the questions it will be
scored on.

Compared:
    index style   summary (name + description) vs full (+ columns)
    k             how many tables retrieval returns before expansion
    expansion     with or without adding foreign-key bridge tables

Usage:
    python evals/retrieval_benchmark.py
"""

from __future__ import annotations

import asyncio
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from agent.mcp_client import call  # noqa: E402
from retrieval.schema_index import SchemaIndex  # noqa: E402
from upload_dataset import assign_splits, load_questions  # noqa: E402

K_VALUES = (4, 5, 6, 8)


def gold_tables(sql: str, known: set[str]) -> set[str]:
    """Tables a reference query reads, by whole-word match on known names."""
    return {t for t in known if re.search(rf"\b{re.escape(t)}\b", sql)}


def score(index: SchemaIndex, qs: list[dict], k: int, expand: bool,
          extras: bool = False) -> tuple[float, float, float]:
    complete = recall_sum = size_sum = 0.0
    for q in qs:
        got = set(index.link(q["question"], k, expand, role=q["role"], extras=extras))
        need = q["_gold"]
        complete += need <= got
        recall_sum += len(need & got) / len(need)
        size_sum += len(got)
    n = len(qs)
    return 100 * complete / n, 100 * recall_sum / n, size_sum / n


def table(index_by_style, qs, label) -> list[tuple]:
    rows = []
    print(f"\n{label}  ({len(qs)} questions)")
    print(f"  {'index':<8} {'k':>3} {'expand':>7} {'extras':>7}   {'all tables found':>17} "
          f"{'tables found':>13} {'tables sent':>12}")
    print("  " + "-" * 74)
    for style, index in index_by_style.items():
        for expand, extras in ((False, False), (True, False), (True, True)):
            for k in K_VALUES:
                full, part, size = score(index, qs, k, expand, extras)
                rows.append((style, k, expand, extras, full, part, size))
                print(f"  {style:<8} {k:>3} {'yes' if expand else 'no':>7} "
                      f"{'yes' if extras else 'no':>7}   "
                      f"{full:>16.1f}% {part:>12.1f}% {size:>12.1f}")
    return rows


def main() -> None:
    schema = asyncio.run(call("get_schema"))
    known = {t["table"] for t in schema}

    qs = load_questions()
    assign_splits(qs)
    qs = [q for q in qs if q.get("reference_sql")]
    for q in qs:
        q["_gold"] = gold_tables(q["reference_sql"], known)
    dev = [q for q in qs if q["_split"] == "dev"]
    held = [q for q in qs if q["_split"] == "heldout"]
    avg_gold = sum(len(q["_gold"]) for q in qs) / len(qs)
    print(f"{len(qs)} SQL questions need {avg_gold:.1f} tables on average "
          f"(of {len(known)}); V0 sends all {len(known)}.")

    indexes = {s: SchemaIndex(schema, style=s) for s in ("summary", "full")}
    dev_rows = table(indexes, dev, "DEV  (used to choose the settings)")

    # choose: highest all-tables-found rate; ties broken by fewer tables sent
    best = max(dev_rows, key=lambda r: (r[4], -r[6]))
    style, k, expand, extras = best[0], best[1], best[2], best[3]
    print(f"\nChosen on dev: index={style}, k={k}, expand={'yes' if expand else 'no'}, "
          f"extras={'yes' if extras else 'no'}  ->  {best[4]:.1f}% of questions get "
          f"every table they need, {best[6]:.1f} tables sent instead of {len(known)}")

    full, part, size = score(indexes[style], held, k, expand, extras)
    print(f"\nHELDOUT with the chosen settings ({len(held)} questions)")
    print(f"  every needed table found: {full:.1f}%   tables found: {part:.1f}%   "
          f"tables sent: {size:.1f} of {len(known)}")

    def linked(q):
        return set(indexes[style].link(q["question"], k, expand,
                                       role=q["role"], extras=extras))
    misses = [q for q in held if not q["_gold"] <= linked(q)]
    if misses:
        print(f"\n  heldout questions still missing a table ({len(misses)}):")
        for q in misses[:12]:
            got = linked(q)
            print(f"    {q['id']:<5} missing {sorted(q['_gold'] - got)}")


if __name__ == "__main__":
    main()

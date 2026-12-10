"""
Check that no solved example gives away a test answer.

V2 shows the model worked examples before it writes its query. If an example
were a test question in disguise, V2's improvement would be copied, not
learned. Every example is compared with every test question two ways:

    meaning   cosine similarity of the questions, using the same embedding
              model as retrieval; paraphrases score high
    SQL shape similarity of the queries' token sequences, in order, with
              numbers and quoted values blanked out; the same query with
              different constants scores high however the questions are
              worded

The withdrawal filter (a long NOT EXISTS clause on rec_hist) is collapsed to
a single token first. It is a shared idiom that the examples are meant to
teach; left in, its length alone made unrelated queries look alike, and the
first version of this check flagged 32 pairs mostly for that reason.

A pair at or above FAIL on either measure fails the check. Pairs above WARN
are listed for a human to read.

Usage:
    python evals/check_example_leakage.py
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from chromadb.utils import embedding_functions  # noqa: E402

FAIL_MEANING, WARN_MEANING = 0.85, 0.75
FAIL_SQL, WARN_SQL = 0.80, 0.65


_WITHDRAWN = re.compile(
    r"not\s+exists\s*\(\s*select\s+1\s+from\s+rec_hist\s+\w+\s+where.*?"
    r"r2\.action_date\s*>\s*\w+\.action_date\s*\)\s*\)", re.S)


def sql_tokens(sql: str) -> list[str]:
    s = sql.lower()
    s = _WITHDRAWN.sub(" not_withdrawn ", s)          # shared idiom -> one token
    s = re.sub(r"'[^']*'", "'?'", s)                   # quoted values
    s = re.sub(r"\b\d+(\.\d+)?\b", "0", s)            # numbers
    return re.findall(r"[a-z_]+|[<>=!]+|'\?'|0", s)


def jaccard(a: list, b: list) -> float:
    """Similarity of two token sequences, in order (0 to 1)."""
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def main() -> int:
    examples = yaml.safe_load((ROOT / "retrieval/examples.yaml").read_text(encoding="utf-8"))
    tests = [q for f in sorted((ROOT / "evals").glob("questions_*.yaml"))
             for q in yaml.safe_load(f.read_text(encoding="utf-8")) or []]

    ef = embedding_functions.DefaultEmbeddingFunction()
    ev = np.array(ef([e["question"] for e in examples]))
    tv = np.array(ef([t["question"] for t in tests]))
    ev /= np.linalg.norm(ev, axis=1, keepdims=True)
    tv /= np.linalg.norm(tv, axis=1, keepdims=True)
    sim = ev @ tv.T

    fails, warns = [], []
    best = []
    for i, e in enumerate(examples):
        j = int(sim[i].argmax())
        best.append((float(sim[i, j]), e["id"], tests[j]["id"]))
        etok = sql_tokens(e["sql"])
        for j, t in enumerate(tests):
            m = float(sim[i, j])
            s = jaccard(etok, sql_tokens(t["reference_sql"])) if t.get("reference_sql") else 0.0
            row = (e["id"], t["id"], m, s, e["question"], t["question"])
            if m >= FAIL_MEANING or s >= FAIL_SQL:
                fails.append(row)
            elif m >= WARN_MEANING or s >= WARN_SQL:
                warns.append(row)

    print(f"{len(examples)} examples x {len(tests)} test questions\n")
    print(f"closest test question to each example (meaning):")
    best.sort(reverse=True)
    for m, eid, tid in best[:8]:
        print(f"  {eid} ~ {tid}  {m:.2f}")
    print(f"  ...\n  median closest match: {sorted(b[0] for b in best)[len(best)//2]:.2f}")

    for label, rows in (("FAIL", fails), ("WARN (read these)", warns)):
        print(f"\n{label}: {len(rows)}")
        for eid, tid, m, s, eq, tq in sorted(rows, key=lambda r: -max(r[2], r[3])):
            print(f"  {eid} vs {tid}  meaning {m:.2f}  sql {s:.2f}")
            print(f"      example: {eq}\n      test:    {tq}")

    print("\n" + ("LEAKAGE CHECK FAILED" if fails else "NO LEAKAGE: no example is too close to a test question"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

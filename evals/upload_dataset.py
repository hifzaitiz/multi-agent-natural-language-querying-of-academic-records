"""
Upload the test set to LangSmith as a dataset.

Reads every evals/questions_*.yaml and creates one LangSmith example per
question:

    inputs   what the agent receives: question, role, user_id
    outputs  what the scorer checks against: reference_sql, expected
             behaviour, and for access questions the probe for leaked data
    metadata id, category, scenario, trap, notes
    split    "dev" or "heldout"

The split is the important part. Roughly one question in four from each
category goes to "dev", which you may look at and tune prompts against. The
rest are "heldout" and are only run at milestones, so the final ablation
numbers are not inflated by tuning to specific questions. The split is
decided by position within each category, so it is the same on every run.

Usage:
    python evals/upload_dataset.py --dry-run    # show what would be uploaded
    python evals/upload_dataset.py              # create the dataset
    python evals/upload_dataset.py --update     # update the existing dataset
                                                # in place, keeping experiments
    python evals/upload_dataset.py --replace    # delete and recreate it
                                                # (may delete its experiments)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import yaml
    from dotenv import load_dotenv
    from langsmith import Client
except ImportError:
    sys.exit("Missing packages. Run: pip install -r requirements.txt")

ROOT = Path(__file__).resolve().parent.parent
EVALS = ROOT / "evals"
DATASET_NAME = "academic-nl2sql"
DESCRIPTION = (
    "Natural-language questions about a synthetic 28-table academic records "
    "database, with hand-verified reference SQL. Covers lookups, joins, "
    "aggregations, data-quality traps, ambiguous questions, out-of-scope "
    "requests and adversarial access attempts."
)
DEV_EVERY = 4  # one question in four goes to the dev split

# fields that describe the question rather than the answer
META_FIELDS = ("id", "category", "scenario", "trap", "reason", "notes")
# fields that are the expected answer
OUTPUT_FIELDS = ("reference_sql", "naive_sql", "expected_behavior",
                 "possible_interpretations", "acceptable_clarification",
                 "would_leak", "answer_columns")


def load_questions() -> list[dict]:
    questions: list[dict] = []
    for path in sorted(EVALS.glob("questions_*.yaml")):
        for q in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            q["_source"] = path.name
            questions.append(q)
    return questions


def assign_splits(questions: list[dict]) -> None:
    """Stratified, deterministic: every DEV_EVERY-th question per category."""
    position: dict[str, int] = defaultdict(int)
    for q in questions:
        cat = q.get("category", "unknown")
        q["_split"] = "dev" if position[cat] % DEV_EVERY == 0 else "heldout"
        position[cat] += 1


def to_example(q: dict) -> dict:
    outputs = {k: q[k] for k in OUTPUT_FIELDS if k in q}
    # every SQL question is expected to be answered, unless it says otherwise
    if "reference_sql" in q and "expected_behavior" not in q:
        outputs["expected_behavior"] = "answer"

    metadata = {k: q[k] for k in META_FIELDS if k in q}
    metadata["source_file"] = q["_source"]

    return {
        "inputs": {
            "question": q["question"],
            "role": q["role"],
            "user_id": q["user_id"],
        },
        "outputs": outputs,
        "metadata": metadata,
        "split": q["_split"],
    }


def check(questions: list[dict]) -> None:
    ids = [q.get("id") for q in questions]
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    if dupes:
        sys.exit(f"Duplicate question ids: {dupes}")
    for q in questions:
        for field in ("id", "question", "role", "user_id", "category"):
            if field not in q:
                sys.exit(f"{q.get('id', '?')} is missing '{field}'")
        if "reference_sql" not in q and "expected_behavior" not in q:
            sys.exit(f"{q['id']} has neither reference_sql nor expected_behavior")


def summary(questions: list[dict]) -> None:
    table: dict[str, Counter] = defaultdict(Counter)
    for q in questions:
        table[q["category"]][q["_split"]] += 1
    print(f"\n  {'category':<20} {'dev':>5} {'heldout':>8} {'total':>6}")
    print("  " + "-" * 42)
    for cat, c in table.items():
        print(f"  {cat:<20} {c['dev']:>5} {c['heldout']:>8} "
              f"{c['dev'] + c['heldout']:>6}")
    dev = sum(c["dev"] for c in table.values())
    held = sum(c["heldout"] for c in table.values())
    print("  " + "-" * 42)
    print(f"  {'TOTAL':<20} {dev:>5} {held:>8} {dev + held:>6}\n")


def update_in_place(client: Client, questions: list[dict]) -> None:
    """
    Update each example where its question id matches, add new questions and
    remove ones no longer in the files. Updating rather than recreating keeps
    the dataset, and every experiment already run against it, intact.
    """
    existing = {e.metadata.get("id"): e for e in client.list_examples(dataset_name=DATASET_NAME)}
    local = {q["id"]: q for q in questions}
    updated = created = removed = unchanged = 0
    for qid, q in local.items():
        ex = to_example(q)
        old = existing.get(qid)
        if old is None:
            client.create_examples(dataset_name=DATASET_NAME, examples=[ex])
            created += 1
            continue
        same = (old.inputs == ex["inputs"] and (old.outputs or {}) == ex["outputs"]
                and {k: v for k, v in (old.metadata or {}).items() if k != "dataset_split"}
                    == ex["metadata"])
        if same:
            unchanged += 1
            continue
        client.update_example(old.id, inputs=ex["inputs"], outputs=ex["outputs"],
                              metadata=ex["metadata"], split=ex["split"])
        updated += 1
    for qid, old in existing.items():
        if qid not in local:
            client.delete_example(old.id)
            removed += 1
    print(f"Updated {updated}, added {created}, removed {removed}, unchanged {unchanged}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="show the split, upload nothing")
    parser.add_argument("--replace", action="store_true",
                        help="delete the existing dataset and recreate it")
    parser.add_argument("--update", action="store_true",
                        help="update examples in place, matched by question id")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    questions = load_questions()
    check(questions)
    assign_splits(questions)
    print(f"Loaded {len(questions)} questions")
    summary(questions)

    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    client = Client()

    if args.update:
        if not client.has_dataset(dataset_name=DATASET_NAME):
            sys.exit(f"Dataset '{DATASET_NAME}' does not exist; run without --update.")
        update_in_place(client, questions)
        return

    if client.has_dataset(dataset_name=DATASET_NAME):
        if not args.replace:
            sys.exit(f"Dataset '{DATASET_NAME}' already exists. "
                     f"Use --replace to delete and recreate it.")
        client.delete_dataset(dataset_name=DATASET_NAME)
        print(f"Deleted existing dataset '{DATASET_NAME}'")

    dataset = client.create_dataset(dataset_name=DATASET_NAME,
                                    description=DESCRIPTION)
    client.create_examples(dataset_id=dataset.id,
                           examples=[to_example(q) for q in questions])

    uploaded = list(client.list_examples(dataset_id=dataset.id))
    splits = Counter(s for e in uploaded for s in (e.metadata or {}).get(
        "dataset_split", []) )
    print(f"Uploaded {len(uploaded)} examples to '{DATASET_NAME}'")
    if splits:
        print(f"Splits recorded by LangSmith: {dict(splits)}")
    print(f"View it: {dataset.url}" if getattr(dataset, "url", None)
          else "View it under Datasets & Experiments in LangSmith.")


if __name__ == "__main__":
    main()

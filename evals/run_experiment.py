"""
Run one agent version over the test set as a scored LangSmith experiment.

Usage:
    python evals/run_experiment.py --version v0 --split dev
    python evals/run_experiment.py --version v0 --split heldout
    python evals/run_experiment.py --version v0 --split dev --limit 5

Splits:
    dev       41 questions you may look at and tune against
    heldout   112 questions run only at milestones; these produce the
              numbers in the final ablation table
    all       both

Every experiment records the version, the exact model and the split as
metadata, so the ablation table can be built later without guessing which
run used what.

Refuses to run with LLM_MODEL=auto. Automatic model selection can switch
models between questions, so two versions could be compared on different
models and the ablation would measure the router rather than the agent.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from langsmith import Client, evaluate  # noqa: E402

import scorer  # noqa: E402

DATASET = "academic-nl2sql"
VERSIONS = {"v0": "agent.v0", "v1": "agent.v1", "v2": "agent.v2", "v3": "agent.v3", "v4": "agent.v4", "v5": "agent.v5"}

# Measured tokens per question, used to check a run fits today's free-tier
# budget before it starts. Later versions make more calls and cost more.
TOKENS_PER_QUESTION = {"v0": 3800, "v1": 2400, "v2": 3000, "v3": 5000, "v4": 5500, "v5": 5500}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=sorted(VERSIONS))
    parser.add_argument("--split", default="dev", choices=["dev", "heldout", "all"])
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--offset", type=int, default=0,
                        help="skip the first N questions, to continue a split over several days")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--ids", help="comma-separated question ids, e.g. to re-run ones that hit the budget")
    parser.add_argument("--group", choices=["sql", "behaviour", "attack"],
                        help="only questions in this group of evals/final_sample.yaml")
    args = parser.parse_args()

    model = os.environ.get("LLM_MODEL", "").strip()
    if not model:
        sys.exit("LLM_MODEL is not set in .env")
    if model.lower() == "auto" or model.lower().endswith("/auto"):
        sys.exit("LLM_MODEL is 'auto'. Pin one exact model for scored runs, "
                 "or versions may be compared on different models.")

    agent = importlib.import_module(VERSIONS[args.version])

    client = Client()
    splits = None if args.split == "all" else [args.split]
    examples = list(client.list_examples(dataset_name=DATASET, splits=splits))
    examples.sort(key=lambda e: e.metadata.get("id", ""))
    if args.group:
        import yaml
        wanted = set(yaml.safe_load((ROOT / "evals" / "final_sample.yaml")
                                    .read_text(encoding="utf-8"))[args.group])
        examples = [e for e in examples if e.metadata.get("id") in wanted]
    if args.ids:
        wanted_ids = {i.strip() for i in args.ids.split(",")}
        examples = [e for e in examples if e.metadata.get("id") in wanted_ids]
    examples = examples[args.offset:]
    if args.limit:
        examples = examples[: args.limit]

    from agent import llm
    need = len(examples) * TOKENS_PER_QUESTION[args.version]
    left = llm.remaining_today()
    print(f"Budget: ~{need:,} tokens needed, {left:,} left today "
          f"({llm.used_today():,} of {llm.DAILY_TOKEN_BUDGET:,} used, UTC day)")
    if need > left:
        fits = left // TOKENS_PER_QUESTION[args.version]
        sys.exit(f"Not enough free-tier budget left today for {len(examples)} "
                 f"questions. About {fits} fit: rerun with --limit {fits}, "
                 f"or wait until tomorrow (UTC).")

    print(f"Running {args.version} on {len(examples)} '{args.split}' questions "
          f"with model {model}")
    results = evaluate(
        agent.run,
        data=examples,
        evaluators=scorer.EVALUATORS,
        experiment_prefix=f"{args.version}-{args.group or args.split}",
        metadata={"version": args.version, "model": model,
                  "split": args.split, "temperature": 0.0,
                  "questions": len(examples), "offset": args.offset,
                  "group": args.group},
        max_concurrency=args.concurrency,
    )
    print(f"\nExperiment: {results.experiment_name}")


if __name__ == "__main__":
    main()

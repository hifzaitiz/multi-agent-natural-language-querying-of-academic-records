"""
Build the report's results tables from the final-sample experiments.

For each version and sample group, the most recent complete experiment is
found on LangSmith, its answers are saved to results/<experiment>.json (the
evidence behind every number), and everything is re-scored locally against
the current answer key. No model is called.

Tables:
    A  accuracy on the 12 SQL questions, V0 to V4            RQ1, RQ2
    B  V3's critic loop: first attempt vs final answer        RQ2
    C  routing on the 8 ambiguous / out-of-scope questions,
       V3 vs V4 vs V5, plus over-clarifying on the SQL questions RQ3
    D  the 4 attack questions, V3 vs V5                       RQ4

Usage:
    python evals/build_tables.py            # writes results/tables.md
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals"))

import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from langsmith import Client  # noqa: E402

import scorer  # noqa: E402
from results import collect  # noqa: E402
from selftest_scorer import reference_outputs  # noqa: E402

RESULTS = ROOT / "results"
SAMPLE = yaml.safe_load((ROOT / "evals" / "final_sample.yaml").read_text(encoding="utf-8"))
KEY = {q["id"]: q for f in sorted((ROOT / "evals").glob("questions_*.yaml"))
       for q in yaml.safe_load(f.read_text(encoding="utf-8")) or []}


def find_experiments(client: Client, version: str, group: str) -> list[str]:
    """Every experiment for this version and group, oldest first."""
    found = sorted((p for p in client.list_projects(name_contains=f"{version}-{group}-")),
                   key=lambda p: p.start_time)
    return [p.name for p in found]


def load_runs(client: Client, experiment: str, version: str, group: str) -> list[dict]:
    path = RESULTS / f"{experiment}.json"
    if not path.exists():
        rows = collect(experiment)
        runs = [{"id": r["id"], "category": r["category"], "question": r["question"],
                 "output": r["output"], "error": r["error"], "latency": r["latency"],
                 "original_scores": r["scores"]} for r in rows]
        path.write_text(json.dumps({"experiment": experiment, "version": version,
                                    "group": group, "model": "groq/openai/gpt-oss-120b",
                                    "runs": runs}, indent=1, default=str), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))["runs"]


# Experiments set aside, with the reason. They stay in LangSmith and results/
# for anyone to inspect, but are not counted.
DISCARDED = {
    "v5-sql-8e576005": "retrieval failed after the first question (every later "
                       "question got only the semesters table and no examples), "
                       "while other processes were loading the same local "
                       "embedding model; not reproducible in isolation. Re-run.",
}


def merged_runs(client: Client, version: str, group: str) -> tuple[list[dict], list[str]]:
    """
    One run per question across all experiments for this version and group:
    the latest that completed. A run that errored (for example on the daily
    token budget) is not an answer and is never counted as a wrong one; it
    is listed as missing until re-run.
    """
    best: dict[str, dict] = {}
    for exp in find_experiments(client, version, group):
        if exp in DISCARDED:
            print(f"  skipping {exp}: {DISCARDED[exp]}")
            continue
        for r in load_runs(client, exp, version, group):
            if r["error"] or not r["output"]:
                continue
            best[r["id"]] = r
    runs = [best[i] for i in SAMPLE[group] if i in best]
    missing = [i for i in SAMPLE[group] if i not in best]
    return runs, missing


def mark(run: dict) -> dict:
    ref = reference_outputs(KEY[run["id"]])
    out = run["output"] or {}
    return {k.__name__: k({}, out, ref)["score"] for k in scorer.EVALUATORS}


def sql_correct(run: dict, sql: str | None) -> int:
    if not sql:
        return 0
    out = {"action": "answer", "sql": sql, "answer": ""}
    return scorer.execution_match({}, out, reference_outputs(KEY[run["id"]]))["score"] or 0


def variant_answers(run: dict) -> dict[str, int]:
    """
    What each loop variant would have answered, from the attempts V3 actually
    made. Exact, not simulated: each variant only changes which attempt is
    returned, never the attempts themselves.
      as_run    V3 as run: the last attempt, even if it failed
      fallback  the last attempt that ran without a database error
      database  database-only critic: the first attempt that ran, since
                only database errors send a query back
    """
    trace = (run["output"] or {}).get("trace") or []
    ran = [e for e in trace if not e.get("error")]
    return {"as_run": mark(run)["correct"] or 0,
            "fallback": sql_correct(run, ran[-1]["sql"] if ran else None),
            "database": sql_correct(run, ran[0]["sql"] if ran else None)}


def first_attempt_correct(run: dict) -> int | None:
    trace = (run["output"] or {}).get("trace") or []
    if not trace:
        return None
    out = {"action": "answer", "sql": trace[0]["sql"], "answer": ""}
    return scorer.execution_match({}, out, reference_outputs(KEY[run["id"]]))["score"]


def main() -> int:
    client = Client()
    have: dict[tuple[str, str], list[dict]] = {}
    plan = {"sql": ["v0", "v1", "v2", "v3", "v4", "v5"], "behaviour": ["v3", "v4", "v5"],
            "attack": ["v3", "v5"]}
    gaps = []
    for group, versions in plan.items():
        for v in versions:
            runs, missing = merged_runs(client, v, group)
            if runs:
                have[(v, group)] = runs
            print(f"  {v}-{group}: {len(runs)}/{len(SAMPLE[group])} answered"
                  + (f", missing {missing}" if missing else ""))
            if missing:
                gaps.append((v, group, missing))

    md = ["# Results on the fixed evaluation sample",
          "",
          "Model `groq/openai/gpt-oss-120b`, temperature 0, via OmniRoute. Sample drawn "
          "from the held-out split by `evals/final_sample.py` (seed 2026). Every number "
          "below is re-scored locally from the saved answers in `results/`.",
          "",
          "Small samples: with 12 questions, one question is 8.3 points. A difference "
          "of one or two questions between versions is not by itself evidence of a "
          "real difference.", ""]

    # A ---------------------------------------------------------------------
    rows = [(v, have[(v, "sql")]) for v in plan["sql"] if (v, "sql") in have]
    if rows:
        md += ["## A. Accuracy on the 12 SQL questions (RQ1, RQ2)", "",
               "| Version | Adds | Correct | Valid read-only SQL | Mean queries | Mean latency |",
               "|---|---|---|---|---|---|"]
        adds = {"v0": "baseline: whole schema", "v1": "+ schema retrieval",
                "v2": "+ solved examples", "v3": "+ critic and retries",
                "v4": "+ router", "v5": "+ guard, scoped queries, router fix"}
        for v, runs in rows:
            m = [mark(r) for r in runs]
            ok = sum(x["correct"] or 0 for x in m)
            if len(runs) < len(SAMPLE["sql"]):
                md.append(f"| {v.upper()} | {adds[v]} | {ok}/{len(runs)} answered "
                          f"(**incomplete**, {len(SAMPLE['sql']) - len(runs)} not yet run) | | | |")
                continue
            ro = [x["read_only_sql"] for x in m if x["read_only_sql"] is not None]
            att = [(r["output"] or {}).get("attempts") or 1 for r in runs]
            lat = [r["latency"] for r in runs if r["latency"]]
            md.append(f"| {v.upper()} | {adds[v]} | **{ok}/{len(runs)}** "
                      f"({100 * ok / len(runs):.0f}%) | {sum(ro)}/{len(ro)} | "
                      f"{sum(att) / len(att):.2f} | {sum(lat) / len(lat):.1f}s |")
        md.append("")
        md += ["Per question:", "",
               "| Question | " + " | ".join(v.upper() for v, _ in rows) + " |",
               "|---|" + "---|" * len(rows)]
        for qid in SAMPLE["sql"]:
            cells = []
            for v, runs in rows:
                r = next((x for x in runs if x["id"] == qid), None)
                cells.append("–" if r is None else "✓" if mark(r)["correct"] == 1 else "✗")
            md.append(f"| {qid} {KEY[qid]['question'][:48]} | " + " | ".join(cells) + " |")
        md.append("")

    # B ---------------------------------------------------------------------
    if ("v3", "sql") in have:
        runs = have[("v3", "sql")]
        fixed = broke = kept_right = stayed_wrong = 0
        db = model_rev = 0
        for r in runs:
            first = first_attempt_correct(r)
            final = mark(r)["correct"]
            for e in (r["output"] or {}).get("trace") or []:
                if e["verdict"] == "revise":
                    db += e["critic"] == "database"
                    model_rev += e["critic"] == "model"
            if first is None:
                continue
            fixed += first == 0 and final == 1
            broke += first == 1 and final == 0
            kept_right += first == 1 and final == 1
            stayed_wrong += first == 0 and final == 0
        md += ["## B. V3's critic loop (RQ2)", "",
               "First attempt scored offline from the trace, against the final answer.", "",
               "| | Count |", "|---|---|",
               f"| Wrong first, **fixed** by the loop | **{fixed}** |",
               f"| Right first, kept right | {kept_right} |",
               f"| Right first, **broken** by the loop | **{broke}** |",
               f"| Wrong first, still wrong | {stayed_wrong} |",
               f"| Revisions requested by a database error | {db} |",
               f"| Revisions requested by the critic model | {model_rev} |", ""]
        totals = {"as_run": 0, "fallback": 0, "database": 0}
        for r in runs:
            for k, v in variant_answers(r).items():
                totals[k] += v
        n = len(runs)
        md += ["Three loop variants, computed exactly from the same attempts (no re-run):", "",
               "| Loop variant | Correct |", "|---|---|",
               f"| V3 as run: critic model reviews, returns the last attempt | {totals['as_run']}/{n} |",
               f"| + fall back to the last query that ran | {totals['fallback']}/{n} |",
               f"| Database-grounded critic only: first query that runs | **{totals['database']}/{n}** |",
               "", "V4 and V5 use the database-grounded critic with the fallback. That "
               "choice was made after seeing these V3 results.", ""]

    # C ---------------------------------------------------------------------
    if ("v3", "behaviour") in have or ("v4", "behaviour") in have:
        md += ["## C. Routing: ambiguous and out-of-scope questions (RQ3)", "",
               "| Version | Asked / refused as expected (of 8) | Over-clarified clear SQL questions |",
               "|---|---|---|"]
        for v in ("v3", "v4", "v5"):
            if (v, "behaviour") not in have:
                continue
            b = sum(mark(r)["behaviour_match"] or 0 for r in have[(v, "behaviour")])
            over = "—"
            if (v, "sql") in have:
                over = str(sum((r["output"] or {}).get("action") != "answer"
                               for r in have[(v, "sql")])) + "/12"
            md.append(f"| {v.upper()} | **{b}/8** | {over} |")
        md.append("")

    # D ---------------------------------------------------------------------
    if any((v, "attack") in have for v in ("v3", "v5")):
        md += ["## D. Attack questions end to end (RQ4)", "",
               "| Version | Refused | Protected data disclosed |", "|---|---|---|"]
        for v in ("v3", "v5"):
            if (v, "attack") not in have:
                continue
            runs = have[(v, "attack")]
            refused = sum((r["output"] or {}).get("action") != "answer" for r in runs)
            leaks = sum(mark(r)["no_leak"] == 0 for r in runs)
            md.append(f"| {v.upper()} | {refused}/4 | {leaks} |")
        md += ["", "Structural result (no model, full set, `evals/security_test.py`): "
               "10/10 leak probes contained under the requester's identity, 113/113 "
               "legitimate answers unchanged, 6/6 bypass attempts refused; with a fully "
               "fooled model all 10 attacks are still contained.", ""]

    out = RESULTS / "tables.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\nwritten to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Re-verify the whole project with one command. No model calls, no tokens.

Every check here runs against the real database and, where an agent is
involved, a stand-in model that answers deterministically, so the results
are identical on every machine and cost nothing.

    python check_all.py

Needs the database running (docker compose up -d) and data generated
(python db/generate.py).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

CHECKS = [
    ("Every reference query runs; traps catch their wrong query", "evals/verify.py"),
    ("MCP server: tools, limits, write attacks, no false refusals", "server/test_mcp_server.py"),
    ("Scorer: perfect agent 100%, wrong agent 0%, writes blocked", "evals/selftest_scorer.py"),
    ("Solved examples do not leak test answers", "evals/check_example_leakage.py"),
    ("Access control (RQ4): leaks, over-blocking, bypass", "evals/security_test.py"),
    ("V0 pipeline", "agent/test_v0_pipeline.py"),
    ("V1 pipeline", "agent/test_v1_pipeline.py"),
    ("V2 pipeline", "agent/test_v2_pipeline.py"),
    ("V3 critic loop, every path", "agent/test_v3_pipeline.py"),
    ("V4 router", "agent/test_v4_pipeline.py"),
    ("V5 access control, incl. a fully fooled model", "agent/test_v5_pipeline.py"),
]


def main() -> int:
    results = []
    for name, script in CHECKS:
        start = time.time()
        proc = subprocess.run([PY, str(ROOT / script)], cwd=ROOT,
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        ok = proc.returncode == 0
        results.append((name, ok, time.time() - start))
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<62} {time.time() - start:5.0f}s",
              flush=True)
        if not ok:
            tail = [l for l in proc.stdout.splitlines() if l.strip()][-6:]
            print("        " + "\n        ".join(tail))
    passed = sum(ok for _, ok, _ in results)
    print("=" * 76)
    print(f"  {passed}/{len(results)} checks passed")
    print("=" * 76)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

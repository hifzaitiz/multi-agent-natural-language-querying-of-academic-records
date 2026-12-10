"""
The language model, reached through OmniRoute, kept inside the free tier.

OmniRoute speaks the OpenAI request format, so the standard openai client
talks to it once pointed at OmniRoute's address. Settings come from .env:

    OMNIROUTE_BASE_URL   default http://localhost:20128/v1
    OMNIROUTE_API_KEY    the key created in OmniRoute's dashboard
    LLM_MODEL            one exact model; never "auto" for scored runs

FREE-TIER GUARDS
----------------
The project runs on Groq's free tier, which for gpt-oss-120b allows 8,000
tokens per minute and 200,000 tokens per day. Measured cost of one V0
question is about 3,700 tokens, almost all of it prompt. Two guards keep
every run inside those limits:

    per-minute brake   waits before a call that would push the last 60
                       seconds over LLM_TOKENS_PER_MINUTE (default 7,500)
    daily budget       refuses a call that would push today's total over
                       LLM_DAILY_TOKEN_BUDGET (default 170,000), leaving a
                       margin under the 200,000 cap

Every call's real token count is appended to .usage/tokens.json (gitignored),
keyed by UTC date, so the daily total survives restarts. remaining_today()
lets the experiment runner refuse a run that would not fit before it starts.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE_URL = os.environ.get("OMNIROUTE_BASE_URL", "http://localhost:20128/v1")
MODEL = os.environ.get("LLM_MODEL", "")
TEMPERATURE = 0.0
TOKENS_PER_MINUTE = int(os.environ.get("LLM_TOKENS_PER_MINUTE", 7500))
DAILY_TOKEN_BUDGET = int(os.environ.get("LLM_DAILY_TOKEN_BUDGET", 170000))
EXPECTED_REPLY_TOKENS = 700          # measured replies were 500 to 600
USAGE_FILE = ROOT / ".usage" / "tokens.json"

_lock = threading.Lock()
_recent: deque[tuple[float, int]] = deque()   # (time, tokens) of recent calls


class BudgetExceeded(RuntimeError):
    """Raised instead of making a call that would break the daily budget."""


@lru_cache(maxsize=1)
def client() -> OpenAI:
    key = os.environ.get("OMNIROUTE_API_KEY", "")
    if not key or key.startswith("paste_"):
        raise RuntimeError("OMNIROUTE_API_KEY is not set in .env")
    return OpenAI(base_url=BASE_URL, api_key=key, timeout=120, max_retries=3)


# ---------------------------------------------------------------------------
# Daily usage ledger
# ---------------------------------------------------------------------------

def _today() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def _ledger() -> dict:
    try:
        return json.loads(USAGE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def used_today() -> int:
    return int(_ledger().get(_today(), {}).get("tokens", 0))


def remaining_today() -> int:
    return max(0, DAILY_TOKEN_BUDGET - used_today())


def _record(tokens: int) -> None:
    ledger = _ledger()
    day = ledger.setdefault(_today(), {"tokens": 0, "calls": 0})
    day["tokens"] += tokens
    day["calls"] += 1
    USAGE_FILE.parent.mkdir(exist_ok=True)
    USAGE_FILE.write_text(json.dumps(ledger, indent=2), encoding="utf-8")


def record_manual(tokens: int, note: str = "") -> None:
    """Credit tokens spent outside this module, e.g. before it existed."""
    with _lock:
        _record(tokens)


def estimate(system: str, user: str) -> int:
    """Rough prompt size (about 3.5 characters per token) plus a reply."""
    return int((len(system) + len(user)) / 3.5) + EXPECTED_REPLY_TOKENS


# ---------------------------------------------------------------------------
# The call
# ---------------------------------------------------------------------------

def _wait_for_minute_window(need: int) -> None:
    while True:
        now = time.monotonic()
        while _recent and now - _recent[0][0] >= 60:
            _recent.popleft()
        in_window = sum(t for _, t in _recent)
        if in_window + need <= TOKENS_PER_MINUTE or not _recent:
            return
        # wait until the oldest call leaves the 60-second window
        time.sleep(max(0.5, 60 - (now - _recent[0][0]) + 0.5))


def complete(system: str, user: str) -> str:
    """One chat completion, inside both free-tier limits. Returns the text."""
    if not MODEL:
        raise RuntimeError("LLM_MODEL is not set in .env")
    need = estimate(system, user)
    with _lock:
        if used_today() + need > DAILY_TOKEN_BUDGET:
            raise BudgetExceeded(
                f"Daily token budget reached: {used_today():,} of "
                f"{DAILY_TOKEN_BUDGET:,} used today (UTC). Try again tomorrow.")
        _wait_for_minute_window(need)
        _recent.append((time.monotonic(), need))

    response = client().chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    actual = response.usage.total_tokens if response.usage else need
    with _lock:
        # replace the estimate with what the call really cost
        for i in range(len(_recent) - 1, -1, -1):
            if _recent[i][1] == need:
                _recent[i] = (_recent[i][0], actual)
                break
        _record(actual)
    return response.choices[0].message.content or ""

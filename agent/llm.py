"""
The language model, reached through OmniRoute, kept inside the free tier.

OmniRoute speaks the OpenAI request format, so the model is created with
LangChain's init_chat_model(provider "openai") pointed at OmniRoute's address.
Settings come from .env:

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

RETRY AND FALLBACK (Lab 8's ModelRetry / ModelFallback ideas, by hand)
----------------------------------------------------------------------
    retry      the chat model retries a failed call 3 times with backoff
               (rate limits, timeouts, server errors), honouring Retry-After
    fallback   LLM_FALLBACK_MODEL in .env (optional). If the main model still
               fails after its retries, or its own daily budget is used up,
               the same call goes to the fallback model. Groq counts free
               tokens per model, so the fallback has its own daily budget
               (LLM_FALLBACK_DAILY_TOKEN_BUDGET, default 170,000).
The scored experiments set no fallback, so every scored answer comes from
LLM_MODEL. LAST_MODEL says which model answered the latest call.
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
from langchain.chat_models import init_chat_model
# the OpenAI-format errors that langchain-openai passes through unchanged
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE_URL = os.environ.get("OMNIROUTE_BASE_URL", "http://localhost:20128/v1")
MODEL = os.environ.get("LLM_MODEL", "")
TEMPERATURE = 0.0
TOKENS_PER_MINUTE = int(os.environ.get("LLM_TOKENS_PER_MINUTE", 7500))
DAILY_TOKEN_BUDGET = int(os.environ.get("LLM_DAILY_TOKEN_BUDGET", 170000))
FALLBACK_MODEL = os.environ.get("LLM_FALLBACK_MODEL", "")
FALLBACK_DAILY_BUDGET = int(os.environ.get("LLM_FALLBACK_DAILY_TOKEN_BUDGET", 170000))
RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
LAST_MODEL = ""
EXPECTED_REPLY_TOKENS = 700          # measured replies were 500 to 600
USAGE_FILE = ROOT / ".usage" / "tokens.json"

_lock = threading.Lock()
_recent_by_model: dict[str, deque] = {}       # model -> (time, tokens) of recent calls


class BudgetExceeded(RuntimeError):
    """Raised instead of making a call that would break the daily budget."""


@lru_cache(maxsize=4)
def chat_model(model: str):
    """
    The chat model, made with LangChain's init_chat_model. OmniRoute speaks the
    OpenAI format, so the provider is "openai" pointed at OmniRoute's address.
    One model object per model name (main and fallback), cached. Its calls show
    up as LLM steps inside the LangSmith trace, with their token counts.
    """
    key = os.environ.get("OMNIROUTE_API_KEY", "")
    if not key or key.startswith("paste_"):
        raise RuntimeError("OMNIROUTE_API_KEY is not set in .env")
    return init_chat_model(model, model_provider="openai", base_url=BASE_URL,
                           api_key=key, temperature=TEMPERATURE, timeout=120,
                           max_retries=3)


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


def used_today(model: str | None = None) -> int:
    """Tokens used today: by the main model (default) or by the model named."""
    day = _ledger().get(_today(), {})
    model = model or MODEL
    if "models" not in day:                 # older entries: all on the main model
        return int(day.get("tokens", 0)) if model == MODEL else 0
    return int(day["models"].get(model, 0))


def _budget(model: str) -> int:
    return DAILY_TOKEN_BUDGET if model == MODEL else FALLBACK_DAILY_BUDGET


def remaining_today(model: str | None = None) -> int:
    model = model or MODEL
    return max(0, _budget(model) - used_today(model))


def _record(tokens: int, model: str | None = None) -> None:
    ledger = _ledger()
    day = ledger.setdefault(_today(), {"tokens": 0, "calls": 0})
    if "models" not in day:
        day["models"] = {MODEL: day["tokens"]} if day["tokens"] else {}
    model = model or MODEL
    day["models"][model] = day["models"].get(model, 0) + tokens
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

def _wait_for_minute_window(recent: deque, need: int) -> None:
    while True:
        now = time.monotonic()
        while recent and now - recent[0][0] >= 60:
            recent.popleft()
        in_window = sum(t for _, t in recent)
        if in_window + need <= TOKENS_PER_MINUTE or not recent:
            return
        # wait until the oldest call leaves the 60-second window
        time.sleep(max(0.5, 60 - (now - recent[0][0]) + 0.5))


def _call(model: str, system: str, user: str, need: int) -> str:
    """One call to one model, inside that model's limits."""
    global LAST_MODEL
    with _lock:
        if used_today(model) + need > _budget(model):
            raise BudgetExceeded(
                f"Daily token budget reached for {model}: {used_today(model):,} of "
                f"{_budget(model):,} used today (UTC). Try again tomorrow.")
        recent = _recent_by_model.setdefault(model, deque())
        _wait_for_minute_window(recent, need)
        recent.append((time.monotonic(), need))

    reply = chat_model(model).invoke(                  # the model retries 3 times
        [("system", system), ("human", user)])
    actual = (reply.usage_metadata or {}).get("total_tokens") or need
    with _lock:
        # replace the estimate with what the call really cost
        for i in range(len(recent) - 1, -1, -1):
            if recent[i][1] == need:
                recent[i] = (recent[i][0], actual)
                break
        _record(actual, model)
        LAST_MODEL = model
    return reply.text or ""


def complete_on(model: str, system: str, user: str) -> str:
    """One call to the model named (no fallback), inside the same limits.
    Used by the LLM-as-judge evaluator (evals/judge_eval.py)."""
    return _call(model, system, user, estimate(system, user))


def complete(system: str, user: str) -> str:
    """
    One chat completion, inside the free-tier limits. Returns the text.
    Tries LLM_MODEL first; if it is out of budget or still failing after its
    retries, tries LLM_FALLBACK_MODEL (when one is set).
    """
    if not MODEL:
        raise RuntimeError("LLM_MODEL is not set in .env")
    need = estimate(system, user)
    models = [MODEL] + ([FALLBACK_MODEL] if FALLBACK_MODEL and FALLBACK_MODEL != MODEL else [])
    error: Exception | None = None
    for model in models:
        try:
            return _call(model, system, user, need)
        except (BudgetExceeded, *RETRYABLE) as exc:
            error = exc                     # try the next model, if any
    raise error

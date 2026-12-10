"""
The language model, reached through OmniRoute.

OmniRoute speaks the OpenAI request format, so the standard openai client
talks to it once pointed at OmniRoute's address. Settings come from .env:

    OMNIROUTE_BASE_URL   default http://localhost:20128/v1
    OMNIROUTE_API_KEY    the key created in OmniRoute's dashboard
    LLM_MODEL            the exact model, e.g. provider/model-name

LLM_MODEL must name one model. "auto" lets OmniRoute switch models between
calls, which is fine while developing but would make V0 and V3 run on
different models and invalidate the ablation. run_experiment.py refuses it.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE_URL = os.environ.get("OMNIROUTE_BASE_URL", "http://localhost:20128/v1")
MODEL = os.environ.get("LLM_MODEL", "")
TEMPERATURE = 0.0


@lru_cache(maxsize=1)
def client() -> OpenAI:
    key = os.environ.get("OMNIROUTE_API_KEY", "")
    if not key or key.startswith("paste_"):
        raise RuntimeError("OMNIROUTE_API_KEY is not set in .env")
    return OpenAI(base_url=BASE_URL, api_key=key, timeout=120, max_retries=2)


def complete(system: str, user: str) -> str:
    """One chat completion. Returns the model's text."""
    if not MODEL:
        raise RuntimeError("LLM_MODEL is not set in .env")
    response = client().chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return response.choices[0].message.content or ""

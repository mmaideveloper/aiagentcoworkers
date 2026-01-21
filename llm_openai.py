from __future__ import annotations

import os
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


def _bool_env(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_openai_client() -> OpenAI:
    """
    Creates an OpenAI client using API key.

    Env vars:
      OPENAI_API_KEY
    """
    api_key = os.environ["OPENAI_API_KEY"]
    return OpenAI(api_key=api_key)


def chat(
    prompt: str,
    *,
    system: str = "You are a helpful assistant.",
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 800,
) -> str:
    """
    Simple one-shot chat call.
    Uses OPENAI_MODEL by default (e.g., gpt-4).
    """
    client = get_openai_client()
    model_name = model or os.getenv("OPENAI_MODEL", "gpt-4")
    if not model_name:
        raise RuntimeError("Missing OPENAI_MODEL (or pass model=...).")

    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def chat_messages(
    messages: List[Dict[str, Any]],
    *,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 800,
) -> str:
    """
    Multi-turn call: pass in messages like:
      [{"role":"system","content":"..."}, {"role":"user","content":"..."}]
    """
    client = get_openai_client()
    model_name = model or os.getenv("OPENAI_MODEL", "gpt-4")
    if not model_name:
        raise RuntimeError("Missing OPENAI_MODEL (or pass model=...).")

    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    # Quick sanity test:
    print(chat("Say hello in one sentence."))
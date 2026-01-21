from __future__ import annotations

import os
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
from openai import AzureOpenAI

# Optional Entra ID auth (Managed Identity / az login)
try:
    from azure.identity import DefaultAzureCredential
except Exception:  # pragma: no cover
    DefaultAzureCredential = None


load_dotenv()


def _bool_env(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_azure_openai_client() -> AzureOpenAI:
    """
    Creates an AzureOpenAI client using either:
      - API Key (AZURE_OPENAI_API_KEY), or
      - Entra ID token via DefaultAzureCredential (AZURE_OPENAI_USE_ENTRA_ID=1)

    Env vars:
      AZURE_OPENAI_ENDPOINT
      AZURE_OPENAI_API_VERSION
      AZURE_OPENAI_API_KEY (if using key auth)
      AZURE_OPENAI_USE_ENTRA_ID (0/1)
    """
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
    use_entra = _bool_env("AZURE_OPENAI_USE_ENTRA_ID", False)

    if use_entra:
        if DefaultAzureCredential is None:
            raise RuntimeError(
                "azure-identity not available. Install it or set AZURE_OPENAI_USE_ENTRA_ID=0."
            )
        credential = DefaultAzureCredential()
        # Azure OpenAI uses the Cognitive Services scope
        token = credential.get_token("https://cognitiveservices.azure.com/.default").token
        return AzureOpenAI(
            azure_endpoint=endpoint,
            api_version=api_version,
            azure_ad_token=token,
        )

    # API key auth
    api_key = os.environ["AZURE_OPENAI_API_KEY"]
    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )


def chat(
    prompt: str,
    *,
    system: str = "You are a helpful assistant.",
    deployment: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 800,
) -> str:
    """
    Simple one-shot chat call.
    Uses AZURE_OPENAI_DEPLOYMENT by default.
    """
    client = get_azure_openai_client()
    model = deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT")
    if not model:
        raise RuntimeError("Missing AZURE_OPENAI_DEPLOYMENT (or pass deployment=...).")

    resp = client.chat.completions.create(
        model=model,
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
    deployment: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 800,
) -> str:
    """
    Multi-turn call: pass in messages like:
      [{"role":"system","content":"..."}, {"role":"user","content":"..."}]
    """
    client = get_azure_openai_client()
    model = deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT")
    if not model:
        raise RuntimeError("Missing AZURE_OPENAI_DEPLOYMENT (or pass deployment=...).")

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    # Quick sanity test:
    print(chat("Say hello in one sentence."))

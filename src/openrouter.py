import os
from typing import Any

MODEL = "openai/gpt-4.1-mini"


def openrouter_configured() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def create_client() -> Any:
    """Create the OpenAI-compatible OpenRouter client."""
    from openai import OpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Export it before starting an evaluation.")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


def ask_openrouter(prompt: str) -> str:
    """Run one OpenAI-compatible completion without ever logging the API key."""
    response = create_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
    )
    return response.choices[0].message.content or ""

"""
Groq LLM client (OpenAI-compatible).

Usage
-----
    from src.llm.groq_client import get_client, chat, chat_with_history

    # Simple one-shot call
    reply = chat("Explain the importance of fast language models")
    print(reply)

    # Context-aware multi-turn call
    history = [
        {"role": "user", "content": "What is eczema?"},
        {"role": "assistant", "content": "Eczema is ..."},
        {"role": "user", "content": "What triggers it?"},
    ]
    reply = chat_with_history(history, system="You are a dermatology assistant.")
    print(reply)
"""
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ─── Constants ────────────────────────────────────────────────────────────────
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"   # fast, capable Groq-hosted model


# ─── Client factory (singleton-style) ─────────────────────────────────────────
_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Return a cached OpenAI-compatible client pointed at Groq."""
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. "
                "Add it to your .env file or export it as an environment variable."
            )
        _client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    return _client


# ─── One-shot helper ──────────────────────────────────────────────────────────
def chat(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    system: str = "You are a helpful assistant.",
    temperature: float = 0.7,
) -> str:
    """
    Send a single user message and return the assistant's reply as a string.

    Parameters
    ----------
    prompt      : The user message to send.
    model       : Groq model ID (default: llama-3.3-70b-versatile).
    system      : System prompt prepended to the conversation.
    temperature : Sampling temperature (0 = deterministic, 1 = creative).
    """
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content


# ─── Multi-turn / history-aware helper ────────────────────────────────────────
def chat_with_history(
    messages: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    system: str = "You are a helpful assistant.",
    temperature: float = 0.7,
) -> str:
    """
    Send a full conversation history to the model and return the next reply.

    Parameters
    ----------
    messages    : List of {"role": "user"|"assistant", "content": "..."} dicts
                  representing the conversation so far (NOT including the system
                  message — that is prepended automatically).
    model       : Groq model ID.
    system      : System prompt prepended before the history.
    temperature : Sampling temperature.
    """
    client = get_client()
    full_messages = [{"role": "system", "content": system}] + messages
    response = client.chat.completions.create(
        model=model,
        messages=full_messages,
        temperature=temperature,
    )
    return response.choices[0].message.content

"""
Step 22 — Groq LLM Generator
=============================
Configures LangChain's ChatGroq integration from environment
variables (.env) and provides a clean wrapper for invoking the LLM.

Environment variables
---------------------
  GROQ_API_KEY     : Required API key for Groq.
  GROQ_MODEL       : Model identifier (default: "llama-3.3-70b-versatile").
  GROQ_TEMPERATURE : Sampling temperature (default: 0.1).
  GROQ_MAX_TOKENS  : Max completion tokens (default: 1536).

Standalone test (basic LLM invocation before integrating retrieval):
  python -m app.rag.generator
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def get_groq_config() -> dict[str, Any]:
    """Read Groq settings from environment variables."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    temperature = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
    max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "1536"))

    return {
        "api_key": api_key,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def get_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> ChatGroq:
    """
    Create and return a configured ChatGroq instance.

    Raises
    ------
    ValueError
        If GROQ_API_KEY is missing from the environment / .env file.
    """
    cfg = get_groq_config()
    api_key = cfg["api_key"]

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from environment variables or .env."
        )

    return ChatGroq(
        api_key=api_key,
        model=model or cfg["model"],
        temperature=cfg["temperature"] if temperature is None else temperature,
        max_tokens=cfg["max_tokens"] if max_tokens is None else max_tokens,
    )


# ==========================================================
# GENERATOR WRAPPER
# ==========================================================

class GroqGenerator:
    """
    Thin wrapper around LangChain ChatGroq for regulatory RAG.

    Supports both:
    - Basic raw prompt invocation (`invoke_raw`) for connectivity tests.
    - Structured system + user prompt generation (`generate`).
    """

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        llm: Optional[ChatGroq] = None,
    ):
        cfg = get_groq_config()
        self.model_name = model or cfg["model"]
        self.temperature = (
            cfg["temperature"] if temperature is None else temperature
        )
        self.max_tokens = (
            cfg["max_tokens"] if max_tokens is None else max_tokens
        )
        self._llm = llm

    @property
    def llm(self) -> ChatGroq:
        if self._llm is None:
            self._llm = get_llm(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        return self._llm

    def invoke_raw(self, prompt: str) -> str:
        """
        Basic single-turn LLM invocation without retrieval context.
        Useful for smoke-testing Groq credentials and model access.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.llm.invoke([HumanMessage(content=prompt)])
        return _extract_text(response.content)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Generate an answer using an explicit system prompt and
        contextualized user prompt.
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = self.llm.invoke(messages)
        return _extract_text(response.content)


def _extract_text(content: Any) -> str:
    """Normalize LangChain AIMessage content (str or content blocks)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


# ==========================================================
# STANDALONE CONNECTIVITY TEST
# ==========================================================

if __name__ == "__main__":
    cfg = get_groq_config()
    print(f"Testing ChatGroq with model={cfg['model']} ...")
    generator = GroqGenerator()
    reply = generator.invoke_raw(
        "In one sentence, what is the role of the Reserve Bank of India (RBI)?"
    )
    print("\nGroq response:\n", reply)

"""
AI provider abstraction: Gemini (cloud) or Ollama (local dev).
Uses Gemini when GEMINI_API_KEY is set; otherwise falls back to Ollama.
"""

import asyncio
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/text-embedding-004")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = "nomic-embed-text"

_gemini_configured = False
_ollama_client = None
_ollama_async_client = None


def use_gemini() -> bool:
    return bool(GEMINI_API_KEY)


def chat_model_name() -> str:
    return GEMINI_MODEL if use_gemini() else OLLAMA_MODEL


def embed_model_name() -> str:
    return GEMINI_EMBED_MODEL if use_gemini() else OLLAMA_EMBED_MODEL


def _configure_gemini() -> None:
    global _gemini_configured
    if _gemini_configured or not GEMINI_API_KEY:
        return
    import google.generativeai as genai

    genai.configure(api_key=GEMINI_API_KEY)
    _gemini_configured = True


def _get_ollama_client():
    global _ollama_client
    if _ollama_client is None:
        import ollama

        _ollama_client = ollama.Client(host=OLLAMA_HOST)
    return _ollama_client


def _get_ollama_async_client():
    global _ollama_async_client
    if _ollama_async_client is None:
        import ollama

        _ollama_async_client = ollama.AsyncClient(host=OLLAMA_HOST)
    return _ollama_async_client


def _gemini_embedding(text: str, task_type: str = "retrieval_document") -> List[float]:
    _configure_gemini()
    import google.generativeai as genai

    result = genai.embed_content(
        model=GEMINI_EMBED_MODEL,
        content=text,
        task_type=task_type,
    )
    return list(result["embedding"])


def _ollama_embedding(text: str) -> List[float]:
    response = _get_ollama_client().embeddings(model=OLLAMA_EMBED_MODEL, prompt=text)
    return response["embedding"]


def get_embedding(text: str) -> List[float]:
    if not text or not str(text).strip():
        return []
    try:
        if use_gemini():
            return _gemini_embedding(text)
        return _ollama_embedding(text)
    except Exception as exc:
        logger.error("Embedding failed (%s): %s", "gemini" if use_gemini() else "ollama", exc)
        return []


async def get_embedding_async(text: str) -> List[float]:
    if not text or not str(text).strip():
        return []
    return await asyncio.to_thread(get_embedding, text)


def _gemini_chat(system: str, user: str) -> Dict[str, Any]:
    _configure_gemini()
    import google.generativeai as genai

    model = genai.GenerativeModel(
        GEMINI_MODEL,
        system_instruction=system or None,
    )
    response = model.generate_content(
        user,
        generation_config=genai.GenerationConfig(
            temperature=0.01,
            max_output_tokens=1200,
            response_mime_type="application/json",
        ),
    )
    content = (response.text or "").strip()
    return {"content": content, "thinking": "", "done_reason": "stop"}


async def _ollama_chat(system: str, user: str) -> Dict[str, Any]:
    client = _get_ollama_async_client()
    response = await client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        format="json",
        think=False,
        options={"temperature": 0.01, "num_predict": 1200},
    )
    message = getattr(response, "message", None)
    if message is None and isinstance(response, dict):
        message = response.get("message")

    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")

    thinking = getattr(message, "thinking", None)
    if thinking is None and isinstance(message, dict):
        thinking = message.get("thinking")

    done_reason = getattr(response, "done_reason", None)
    if done_reason is None and isinstance(response, dict):
        done_reason = response.get("done_reason")

    return {
        "content": (content or "").strip(),
        "thinking": thinking or "",
        "done_reason": done_reason,
    }


async def chat_async(system: str, user: str) -> Dict[str, Any]:
    try:
        if use_gemini():
            return await asyncio.to_thread(_gemini_chat, system, user)
        return await _ollama_chat(system, user)
    except Exception as exc:
        logger.error("Chat failed (%s): %s", "gemini" if use_gemini() else "ollama", exc)
        raise

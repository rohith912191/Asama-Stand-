"""Tiny JSON-over-HTTP helper with retries, shared by every hosted-model adapter.
Base URLs are env-overridable (OPENAI_BASE_URL, COHERE_BASE_URL, ANTHROPIC_BASE_URL) so adapters can be
pointed at Ollama/vLLM/Groq or at a local mock server in tests."""
import os, time
import httpx


def base(name: str, default: str) -> str:
    return os.getenv(name, default).rstrip("/")


def post_json(url: str, body: dict, headers: dict | None = None, timeout: float = 30.0, retries: int = 2) -> dict:
    last = None
    for attempt in range(retries + 1):
        try:
            r = httpx.post(url, json=body, headers=headers or {}, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.5 * 2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            last = e
            if attempt < retries and not (isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500
                                          and e.response.status_code != 429):
                time.sleep(0.5 * 2 ** attempt)
                continue
            break
    raise RuntimeError(f"HTTP call to {url} failed: {last}")

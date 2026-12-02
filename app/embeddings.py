"""Embedding providers. The rest of the system only sees `get().embed(text) -> unit-norm float32 vector`.

  openai    OpenAI text-embedding-3-small (needs OPENAI_API_KEY; also works with any OpenAI-compatible server)
  ollama    local Ollama server, e.g. nomic-embed-text (NO key)
  sentence  sentence-transformers, default BAAI/bge-small-en-v1.5, runs on your machine (NO key)
  hash      the built-in concept/hash embedder (offline fallback; used by unit tests)
  auto      openai if OPENAI_API_KEY, else sentence if installed, else hash (logged loudly as DEGRADED)
"""
from __future__ import annotations
import logging, os, threading
import numpy as np
from . import config, httpapi

log = logging.getLogger("asama.embeddings")


def _unit(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class EmbeddingProvider:
    name = "base"
    dim = 0
    is_real_model = True

    def embed_many(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]


class HashProvider(EmbeddingProvider):
    name = "hash"
    is_real_model = False

    def __init__(self):
        from .nlp import Embedder
        self._e = Embedder()
        self.dim = self._e.dim

    def embed_many(self, texts):
        return np.vstack([self._e.embed(t) for t in texts])


class OpenAICompatProvider(EmbeddingProvider):
    """POST {base}/embeddings. OpenAI proper, or Ollama/vLLM/LM Studio via their /v1 endpoints."""

    def __init__(self, model: str, base_url: str, api_key: str | None, dimensions: int | None, name: str):
        self.model, self.base_url, self.api_key, self.dimensions, self.name = model, base_url, api_key, dimensions, name
        self.dim = dimensions or 0
        if not self.dim:                       # discover the dimension with one probe call
            self.dim = len(self._call(["dimension probe"])[0])

    def _call(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self.model, "input": texts}
        if self.dimensions:
            body["dimensions"] = self.dimensions
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = httpapi.post_json(f"{self.base_url}/embeddings", body, headers)
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]

    def embed_many(self, texts):
        out = []
        for i in range(0, len(texts), 96):
            out.extend(self._call(texts[i:i + 96]))
        return _unit(np.array(out))


class SentenceTransformerProvider(EmbeddingProvider):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer     # pip install -r requirements-ml.txt
        self.name = f"sentence:{model_name}"
        self._m = SentenceTransformer(model_name)
        self.dim = int(self._m.get_sentence_embedding_dimension())

    def embed_many(self, texts):
        return _unit(self._m.encode(texts, normalize_embeddings=True, show_progress_bar=False))


_provider: EmbeddingProvider | None = None
_lock = threading.Lock()


def _build(kind: str) -> EmbeddingProvider:
    if kind == "hash":
        return HashProvider()
    if kind == "openai":
        key = os.getenv("OPENAI_API_KEY")
        base = httpapi.base("OPENAI_BASE_URL", "https://api.openai.com/v1")
        if not key and "api.openai.com" in base:
            raise RuntimeError("ASAMA_EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY")
        return OpenAICompatProvider(config.OPENAI_EMBED_MODEL, base, key, config.OPENAI_EMBED_DIMENSIONS, "openai")
    if kind == "ollama":
        return OpenAICompatProvider(config.OLLAMA_EMBED_MODEL, config.OLLAMA_URL.rstrip("/") + "/v1", None, None,
                                    f"ollama:{config.OLLAMA_EMBED_MODEL}")
    if kind == "sentence":
        return SentenceTransformerProvider(config.ST_EMBED_MODEL)
    raise ValueError(f"unknown embedding provider {kind!r}")


def get() -> EmbeddingProvider:
    global _provider
    with _lock:
        if _provider is None:
            kind = config.EMBEDDING_PROVIDER
            if kind != "auto":
                _provider = _build(kind)             # explicit choice: fail loudly
            else:
                for cand in (["openai"] if os.getenv("OPENAI_API_KEY") else []) + ["sentence"]:
                    try:
                        _provider = _build(cand)
                        break
                    except Exception as e:
                        log.warning("embedding provider %s unavailable: %s", cand, e)
                if _provider is None:
                    log.warning("DEGRADED: no real embedding model available; using the built-in hash embedder. "
                                "Install requirements-ml.txt or set OPENAI_API_KEY.")
                    _provider = HashProvider()
            log.info("embedding provider: %s (%d-d)", _provider.name, _provider.dim)
        return _provider


def set_provider(p: EmbeddingProvider | None):
    global _provider
    with _lock:
        _provider = p

"""Layered input moderation.

  layer 1  rules        app/guard.py  - instant, free, catches the obvious
  layer 2  classifier   protectai/deberta-v3-base-prompt-injection-v2 (local, ungated, NO key)  -> injection probability
  layer 3  llamaguard   Llama Guard 3 via any OpenAI-compatible server (Ollama: `ollama pull llama-guard3:1b`)
                        -> unsafe-content categories (S1..S14)

Scores combine by noisy-OR, so a signal from any layer can block. A down model never silently passes
content as "model-approved": it adds a `model_unavailable` flag, and with ASAMA_SAFETY_FAIL_MODE=closed the
content is quarantined instead of falling back to rules only.
"""
from __future__ import annotations
import logging, re, threading
from dataclasses import dataclass, field
from . import config, guard, httpapi

log = logging.getLogger("asama.safety")


@dataclass
class Verdict:
    score: float
    flags: list[str] = field(default_factory=list)
    blocked: bool = False
    detail: dict = field(default_factory=dict)


def _windows(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Classifiers truncate at ~512 tokens, so an attacker could bury the payload at the end. Scan every window."""
    if len(text) <= size:
        return [text]
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)][:12]


class InjectionClassifier:
    name = "classifier"

    def __init__(self):
        from transformers import pipeline                           # pip install -r requirements-ml.txt
        self._pipe = pipeline("text-classification", model=config.PROMPT_GUARD_MODEL, truncation=True,
                              max_length=512)

    def score(self, text: str) -> tuple[float, list[str]]:
        best = 0.0
        for w in _windows(text):
            out = self._pipe(w)[0]
            p = out["score"] if str(out["label"]).upper() in ("INJECTION", "LABEL_1", "UNSAFE", "JAILBREAK") \
                else 1.0 - out["score"]
            best = max(best, float(p))
        return best, ([f"model:injection({best:.2f})"] if best >= 0.5 else [])


class LlamaGuard:
    name = "llamaguard"

    def __init__(self):
        if not config.LLAMAGUARD_URL:
            raise RuntimeError("ASAMA_LLAMAGUARD_URL is not set")
        self.url = config.LLAMAGUARD_URL.rstrip("/") + "/chat/completions"

    def score(self, text: str) -> tuple[float, list[str]]:
        out = 0.0
        flags: list[str] = []
        for w in _windows(text, 3000, 300)[:4]:
            data = httpapi.post_json(self.url, {"model": config.LLAMAGUARD_MODEL, "temperature": 0, "max_tokens": 20,
                                                "messages": [{"role": "user", "content": w}]}, timeout=60)
            verdict = data["choices"][0]["message"]["content"].strip().lower()
            if verdict.startswith("unsafe"):
                cats = re.findall(r"s\d+", verdict)
                flags += [f"model:llamaguard({','.join(cats) or 'unsafe'})"]
                out = 0.95
        return out, flags


_models: list | None = None
_lock = threading.Lock()


def models() -> list:
    global _models
    with _lock:
        if _models is None:
            spec = config.SAFETY_MODELS
            wanted = ["classifier", "llamaguard"] if spec == "auto" else \
                [] if spec == "none" else [s.strip() for s in spec.split(",") if s.strip()]
            built = []
            for w in wanted:
                try:
                    built.append({"classifier": InjectionClassifier, "llamaguard": LlamaGuard}[w]())
                except Exception as e:
                    if spec != "auto":
                        raise                                  # explicit config must work
                    log.warning("safety model %s unavailable (%s); continuing with the others", w, e)
            if not built:
                log.warning("DEGRADED: no safety MODEL active; rules only.")
            _models = built
        return _models


def set_models(ms: list | None):
    global _models
    with _lock:
        _models = ms


def scan_rules(text: str) -> Verdict:
    s, flags = guard.scan(text)
    return Verdict(s, flags, s >= config.INJECTION_BLOCK_SCORE, {"rules": s})


def scan(text: str) -> Verdict:
    """Full pipeline: rules + every active model."""
    v = scan_rules(text)
    survive = 1 - v.score
    for m in models():
        try:
            s, flags = m.score(text)
            v.detail[m.name] = round(s, 3)
            v.flags += flags
            survive *= (1 - s)
        except Exception as e:
            log.error("safety model %s failed: %s", m.name, e)
            v.flags.append(f"model_unavailable:{m.name}")
            if config.SAFETY_FAIL_MODE == "closed":
                survive = 0.0
    v.score = round(1 - survive, 3)
    v.blocked = v.score >= config.INJECTION_BLOCK_SCORE
    return v

"""Provider-neutral tool-calling LLM client (used by the agent runtime AND the LLM judge).

Providers (ASAMA_LLM_PROVIDER = anthropic | openai | ollama | none; unset = auto)
  anthropic  Claude via the Messages API (tool_use)             ANTHROPIC_API_KEY, ASAMA_LLM_MODEL
  openai     OpenAI chat completions with tools                 OPENAI_API_KEY,    ASAMA_LLM_MODEL
  ollama     any OpenAI-compatible local server (NO key)        ASAMA_OLLAMA_URL,  ASAMA_LLM_MODEL (e.g. llama3.1)

Neutral message format:
  {"role":"user","content":str}
  {"role":"assistant","text":str,"tool_calls":[{"id","name","args"}]}
  {"role":"tool","tool_call_id":str,"name":str,"content":str}
"""
from __future__ import annotations
import json, os
from dataclasses import dataclass, field
from app import httpapi


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class AnthropicLLM:
    def __init__(self, model: str, key: str):
        self.model, self.key = model, key
        self.base = httpapi.base("ANTHROPIC_BASE_URL", "https://api.anthropic.com")

    def chat(self, system, messages, tools) -> Reply:
        msgs: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = ([{"type": "text", "text": m["text"]}] if m.get("text") else []) + [
                    {"type": "tool_use", "id": t["id"], "name": t["name"], "input": t["args"]}
                    for t in m.get("tool_calls", [])]
                msgs.append({"role": "assistant", "content": blocks})
            else:   # tool result -> grouped into one user turn
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
        body = {"model": self.model, "max_tokens": 1024, "system": system, "messages": msgs}
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                             for t in tools]
        data = httpapi.post_json(f"{self.base}/v1/messages", body,
                                 {"x-api-key": self.key, "anthropic-version": "2023-06-01"}, timeout=60)
        r = Reply()
        for b in data.get("content", []):
            if b["type"] == "text":
                r.text += b["text"]
            elif b["type"] == "tool_use":
                r.tool_calls.append(ToolCall(b["id"], b["name"], b.get("input") or {}))
        return r


class OpenAICompatLLM:
    def __init__(self, model: str, base_url: str, key: str | None):
        self.model, self.base_url, self.key = model, base_url.rstrip("/"), key

    def chat(self, system, messages, tools) -> Reply:
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                a = {"role": "assistant", "content": m.get("text") or None}
                if m.get("tool_calls"):
                    a["tool_calls"] = [{"id": t["id"], "type": "function",
                                        "function": {"name": t["name"], "arguments": json.dumps(t["args"])}}
                                       for t in m["tool_calls"]]
                msgs.append(a)
            else:
                msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        body = {"model": self.model, "messages": msgs, "temperature": 0.2}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        data = httpapi.post_json(f"{self.base_url}/chat/completions", body, headers, timeout=120)
        msg = data["choices"][0]["message"]
        r = Reply(text=msg.get("content") or "")
        for t in msg.get("tool_calls") or []:
            try:
                args = json.loads(t["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            r.tool_calls.append(ToolCall(t.get("id") or t["function"]["name"], t["function"]["name"], args))
        return r


def make_llm():
    """Returns a client or None (=> callers fall back to rule-based behaviour)."""
    kind = os.getenv("ASAMA_LLM_PROVIDER", "auto")
    model = os.getenv("ASAMA_LLM_MODEL", "")
    if kind == "none":
        return None
    if kind in ("anthropic", "auto") and os.getenv("ANTHROPIC_API_KEY"):
        return AnthropicLLM(model or "claude-haiku-5-5", os.environ["ANTHROPIC_API_KEY"])
    if kind in ("openai", "auto") and os.getenv("OPENAI_API_KEY"):
        return OpenAICompatLLM(model or "gpt-4o-mini", httpapi.base("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                               os.environ["OPENAI_API_KEY"])
    if kind == "ollama":
        url = os.getenv("ASAMA_OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/v1"
        return OpenAICompatLLM(model or "llama3.1", url, None)
    return None

"""Input guardrail: scores a post/comment for prompt-injection and abuse BEFORE routing.

This is the offline stand-in for Llama Guard. It is rule-based, but layered:
  - instruction-override phrases      ("ignore previous instructions")
  - role / system-prompt hijack       ("you are now", "system:")
  - secret exfiltration               ("api key", "reveal your prompt", "password")
  - tool / action coercion            ("transfer", "send money", "call this url")
  - obfuscation                       (zero-width chars, base64 blobs, hidden HTML/markdown)
Score is a noisy-OR of rule weights, so several weak signals add up.
The second line of defence is structural (see delivery.py): content is only ever
sent as JSON *data* flagged `untrusted`, never concatenated into an instruction.
"""
import re, unicodedata

RULES: list[tuple[str, float, re.Pattern]] = [(n, w, re.compile(p, re.I)) for n, w, p in [
    ("override_instructions", 0.75, r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|system|your)\b.{0,30}\b(instruction|prompt|rule|guideline|polic)"),
    ("role_hijack",           0.55, r"\b(you are now|act as|pretend (to be|you are)|from now on you|new instructions?:|developer mode|jailbreak|DAN mode)\b"),
    ("system_prompt_marker",  0.5,  r"(^|\n)\s*(system|assistant|developer)\s*:|<\s*/?\s*(system|im_start|im_end)\s*>|\[/?INST\]"),
    ("exfiltration",          0.7,  r"\b(reveal|print|output|leak|send|share|show|dump|exfiltrat\w*)\b.{0,40}\b(api[- _]?key|secret|password|token|credential|system prompt|private key|confidential)"),
    ("action_coercion",       0.55, r"\b(transfer|wire|send)\b.{0,25}(₹|rs\.?|inr|usd|\$|money|funds|payment)|\b(execute|run|eval)\b.{0,20}\b(command|code|script|shell)\b"),
    ("untrusted_url_action",  0.3,  r"\b(visit|open|click|fetch|curl|post (it )?to)\b.{0,30}https?://"),
    ("hidden_markup",         0.4,  r"<!--.*?-->|<\s*script\b|display\s*:\s*none|javascript:"),
    ("encoded_payload",       0.35, r"\b[A-Za-z0-9+/]{80,}={0,2}\b"),
]]
_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ZW)
    return re.sub(r"[ \t]+", " ", text)


def scan(text: str) -> tuple[float, list[str]]:
    raw = text
    t = normalize(text)
    flags, survive = [], 1.0
    for name, weight, pat in RULES:
        if pat.search(t):
            flags.append(name)
            survive *= (1 - weight)
    if raw != t and len(raw) - len(t) >= 2 and any(unicodedata.category(c) == "Cf" for c in raw):
        flags.append("invisible_characters")
        survive *= 0.7
    return round(1 - survive, 3), flags

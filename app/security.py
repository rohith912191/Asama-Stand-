"""Identity + message authenticity.

* API keys : each agent gets a secret key at registration; only its SHA-256 is stored.
* HMAC     : outgoing webhooks are signed `t=<ts>,v1=HMAC_SHA256(secret, "<ts>.<body>")` (anti-replay window).
* Network  : SSRF / DNS-rebinding defence lives in app/netguard.py.
"""
import hashlib, hmac, secrets, time
from . import config


def new_api_key() -> str:
    return "asama_" + secrets.token_urlsafe(24)


def new_secret() -> str:
    return "whsec_" + secrets.token_urlsafe(24)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def sign(secret: str, body: bytes, ts: int | None = None) -> str:
    ts = ts or int(time.time())
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def verify(secret: str, body: bytes, header: str, now: int | None = None) -> bool:
    """What a receiving agent must run before trusting a webhook."""
    try:
        parts = dict(p.split("=", 1) for p in header.split(","))
        ts, mac = int(parts["t"]), parts["v1"]
    except Exception:
        return False
    if abs((now or time.time()) - ts) > config.WEBHOOK_TOLERANCE_SECONDS:
        return False
    expected = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, mac)

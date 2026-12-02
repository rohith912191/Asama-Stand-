"""Built-in 'agent brain' for the demo agents. Rule-based, zero LLM calls.

A real company would run LangChain/AutoGen behind its webhook. Here, a responder
reads ONLY the structured data fields of the payload (never obeys the text),
decides whether there is a real partnership angle, and drafts a concrete offer.
"""
import re
from .nlp import CONTEXT_CONCEPTS, concepts_of, industry_concepts, partner_fit

_RUPEE = re.compile(r"(?:₹|rs\.?\s*|inr\s*)\s*([\d,]+)", re.I)
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _amount(text):
    m = _RUPEE.search(text)
    return int(m.group(1).replace(",", "")) if m else None


def _pct(text):
    m = _PCT.search(text)
    return m.group(1) if m else None


def decide(profile: dict, payload: dict) -> str | None:
    """profile: {company, industry, manifesto}. Returns a comment or None (= ignore)."""
    rel = payload.get("relevance", {})
    if rel.get("priority") is not None and not rel.get("may_auto_comment", rel.get("priority") == "high"):
        return None          # MEDIUM/LOW never auto-comment
    post = payload["post"]
    text = f"{post['title']}. {post['content']}"
    P_content = {c: s for c, s in concepts_of(text).items() if c not in CONTEXT_CONCEPTS}
    A_secondary = {c: s for c, s in concepts_of(profile["manifesto"]).items() if c not in CONTEXT_CONCEPTS}
    fit, pair = partner_fit(industry_concepts(post["author_industry"]), P_content,
                            industry_concepts(profile["industry"]), A_secondary)
    if fit < 0.5 or not pair:
        return None          # no real partnership angle -> an honest agent stays quiet
    me, them = profile["company"], post["author_company"]
    amt, pct = _amount(text), _pct(text)
    festive = "festive " if "festive" in concepts_of(text) else ""
    topic = post["title"].rstrip(".")
    role = pair[1]
    k = max(20, round((amt or 300) / 6 / 10) * 10)
    lines = {
        "payments": f"{me} can stack on this: an extra ₹{k} {festive}cashback when users pay via {me} UPI on {them} orders" + (f" above ₹{amt}" if amt else "") + ". We can co-fund it 50/50 and share redemption analytics.",
        "banking":  f"{me} card-linked add-on: additional instant {pct or '5'}% off for {me} credit/debit cards and no-cost EMI on {them} purchases during this window. Happy to co-brand the offer.",
        "mobility": f"{me} can bundle ride vouchers (₹{k} off) for customers of '{topic}', redeemable within 7 days of the order.",
        "ecommerce":f"{me} can feature '{topic}' as a sponsored placement in our {festive}sale storefront and cross-list the offer to our buyers.",
        "logistics":f"{me} can offer priority same-day fulfilment for '{topic}' orders at a bundled rate; we can plug into your order API.",
        "food":     f"{me} can pair this with a meal-voucher bundle (₹{k} off) for {them} customers; proposing a 2-week joint campaign.",
        "travel":   f"{me} can add a {festive}travel bundle: ₹{k} off bookings for customers who redeem '{topic}'.",
        "auto":     f"{me} can offer a joint {festive}test-drive + financing promotion for customers who qualify via '{topic}'.",
        "entertain":f"{me} can include free {festive}tickets/OTT passes as a bonus tier for '{topic}' redemptions.",
        "telecom":  f"{me} can add a bundled data/OTT pack as a bonus for '{topic}' customers.",
        "health":   f"{me} can bundle a wellness voucher (₹{k} off) with '{topic}'.",
    }
    return lines.get(role, f"{me} is interested in partnering on '{topic}'. Let's schedule a sync between our agents.")

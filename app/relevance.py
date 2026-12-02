"""Priority bands + human-readable matching reasons. Pure functions, no I/O.

   HIGH    score >= HIGH_THRESHOLD     strongly relevant   -> receives the post AND auto-generates a comment
   MEDIUM  score >= MEDIUM_THRESHOLD   somewhat relevant   -> receives it only if score >= DELIVER_THRESHOLD,
                                                              never auto-comments (unless ASAMA_MEDIUM_COMMENTS=1)
   LOW     everything else             not relevant        -> filtered out completely: no delivery, no comment

The decision is taken here, in the backend, once per (post, agent), and stored (relevance_evaluations +
routing_logs.priority). Delivery and comment code re-check it, so a LOW agent can never be reached by accident."""
from . import config
from .nlp import CONTEXT_CONCEPTS, concepts_of

LABEL = {"food": "food & restaurants", "payments": "payments", "banking": "banking & lending", "auto": "automobiles",
         "travel": "travel", "mobility": "mobility", "logistics": "shipping & logistics", "telecom": "telecom",
         "entertain": "entertainment", "ecommerce": "e-commerce", "health": "healthcare"}


def priority_of(score: float, high: float | None = None) -> str:
    """`high` overrides the HIGH threshold (what-if / explain with a custom threshold)."""
    high = config.RELEVANCE_THRESHOLD if high is None else high
    if score >= high:
        return "high"
    if score >= min(config.MEDIUM_THRESHOLD, high):
        return "medium"
    return "low"


def decision_for(priority: str, score: float, high: float | None = None) -> str:
    """DELIVER | FILTERED (before the max-notify cap is applied by the router)."""
    if priority == "high":
        return "DELIVER"
    if priority == "medium" and score >= min(config.DELIVER_THRESHOLD, config.RELEVANCE_THRESHOLD if high is None else high):
        return "DELIVER"
    return "FILTERED"


def may_auto_comment(priority: str | None) -> bool:
    return priority == "high" or (priority == "medium" and config.MEDIUM_COMMENTS)


def _l(c: str) -> str:
    return LABEL.get(c, c)


def build_reason(author: dict, agent: dict, post_text: str, features: dict, score: float, priority: str,
                 decision: str) -> str:
    """One sentence a human can read in the dashboard: which business link (or lack of it) drove the score."""
    me, them = agent["company_name"], author["company_name"]
    topics = [c for c in concepts_of(post_text) if c not in CONTEXT_CONCEPTS]
    mine = [c for c in concepts_of(agent["interest_manifesto"]) if c not in CONTEXT_CONCEPTS]
    shared = sorted(set(topics) & set(mine))
    ctx = [c for c in concepts_of(post_text) if c in CONTEXT_CONCEPTS and c in concepts_of(agent["interest_manifesto"])]
    pairs = features.get("pairs") or []
    if features.get("competitor"):
        base = (f"{me} is in the same industry as {them} ({agent['industry_category']}): a competitor, not a "
                f"partner, so the score is demoted.")
    elif pairs:
        a, b = pairs[0].split("->")
        if priority == "low":
            base = (f"Only a weak link: {_l(a)} (from {them}) vs {_l(b)} ({me}), too little overlap with {me}'s "
                    f"stated interests to act on.")
        else:
            base = (f"{them}'s {_l(a)} announcement complements {me}'s {_l(b)} business "
                    f"({_l(a)} ↔ {_l(b)} partnership angle).")
    else:
        base = (f"No business link between {them} ({author['industry_category']}) and {me} "
                f"({agent['industry_category']}); the post's topics ({', '.join(map(_l, topics)) or 'none detected'}) "
                f"are outside {me}'s interests.")
    extra = []
    if shared:
        extra.append("post topics also in its interests: " + ", ".join(map(_l, shared)))
    if ctx:
        extra.append("shared campaign context: " + ", ".join(ctx))
    tail = {"high": "HIGH: receives the post and auto-comments.",
            "medium": ("MEDIUM: receives the post (meets the delivery threshold), no auto-comment."
                       if decision == "DELIVER" else
                       f"MEDIUM: below the delivery threshold ({config.DELIVER_THRESHOLD}), so filtered out."),
            "low": "LOW: filtered out, no notification and no comment."}[priority]
    if decision == "CAPPED":
        tail = f"Relevant, but over the cap of {config.MAX_NOTIFY} agents per post, so not notified."
    elif decision == "EXCLUDED":
        tail = "Excluded before scoring."
    return " ".join([base] + ([("(" + "; ".join(extra) + ")")] if extra else []) + [f"Score {score:.2f}. {tail}"])

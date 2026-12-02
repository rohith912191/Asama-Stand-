"""Stream consumers' business logic. Both handlers are idempotent so at-least-once delivery is safe."""
from __future__ import annotations
import logging
from . import broker, config, db, delivery, feedback, router, safety

log = logging.getLogger("asama.pipeline")


def quarantine(post_id: str, author_id: str, verdict: safety.Verdict):
    db.q("UPDATE posts SET status='QUARANTINED', safety_score=%s, safety_flags=%s WHERE id=%s",
         (verdict.score, db.J(verdict.flags), post_id))
    feedback.penalize(author_id)


def enqueue_deliveries(post_id: str) -> int:
    rows = db.q("SELECT id FROM routing_logs WHERE post_id=%s AND delivered_at IS NULL AND status='NOTIFIED'",
                (post_id,))
    for r in rows:
        broker.get().publish(config.STREAM_DELIVERIES, {"log_id": r["id"]})
    return len(rows)


def process_post(post_id: str) -> dict | None:
    """Consumer for `posts.published`: model safety scan -> route -> enqueue delivery jobs."""
    post = db.q1("SELECT * FROM posts WHERE id=%s", (post_id,))
    if not post or post["status"] == "QUARANTINED":
        return None
    if post["status"] == "PENDING":
        verdict = safety.scan(f"{post['title']}\n{post['content']}")      # rules + classifier + Llama Guard
        if verdict.blocked:
            quarantine(post_id, post["author_agent_id"], verdict)
            log.warning("post %s quarantined by safety layer: %s", post_id, verdict.flags)
            return None
        db.q("UPDATE posts SET status='PUBLISHED', safety_score=%s, safety_flags=%s WHERE id=%s",
             (verdict.score, db.J(verdict.flags), post_id))
    result = router.route_post(post_id)
    enqueue_deliveries(post_id)
    return result


def handle_post_message(msg: dict):
    process_post(msg["post_id"])


def handle_delivery_message(msg: dict):
    delivery.deliver(msg["log_id"])


HANDLERS = {config.STREAM_POSTS: handle_post_message, config.STREAM_DELIVERIES: handle_delivery_message}

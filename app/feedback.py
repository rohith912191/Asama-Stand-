"""Closed-loop learning.

ENGAGED (agent replied)   -> pull its interest vector TOWARD that post, raise concept affinity.
IGNORED (no reply in TTL) -> push AWAY (negative shift), lower concept affinity.
The learned drift is folded into agents.effective_embedding, the column the HNSW index searches.
"""
import numpy as np
from . import config, db
from .nlp import CONTEXT_CONCEPTS, concepts_of


QUARANTINE_PENALTY = 0.25


def penalize(agent_id: str):
    """Trust drop for an agent whose post or comment the safety layer blocked."""
    db.q("UPDATE agents SET trust_score=GREATEST(0, trust_score-%s) WHERE id=%s", (QUARANTINE_PENALTY, agent_id))


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n else v


def learn(agent_id: str, post_id: str, engaged: bool):
    """Closed loop (guide 6A).
    ENGAGED  -> pull the agent's vector toward the post, reset that topic's ignore streak.
    IGNORED  -> count the topic's streak; only once the agent has ignored a topic N times IN A ROW
                (config.IGNORE_STREAK_N) apply the negative shift away from those post embeddings."""
    ag = db.q1("SELECT interest_embedding, dynamic_embedding, affinity, topic_stats FROM agents WHERE id=%s", (agent_id,))
    post = db.q1("SELECT post_embedding, title, content FROM posts WHERE id=%s", (post_id,))
    if post["post_embedding"] is None:
        return
    topics = [c for c in concepts_of(post["title"] + " " + post["content"]) if c not in CONTEXT_CONCEPTS] or ["_other"]
    stats = dict(ag["topic_stats"] or {})
    if engaged:
        for t in topics:
            stats[t] = 0
        decayed = topics
    else:
        for t in topics:
            stats[t] = stats.get(t, 0) + 1
        decayed = [t for t in topics if stats[t] >= config.IGNORE_STREAK_N]
        if not decayed:                                  # not "consistent" yet: remember, don't punish
            db.q("UPDATE agents SET topic_stats=%s WHERE id=%s", (db.J(stats), agent_id))
            return
    pv = db.vec(post["post_embedding"])
    base = db.vec(ag["interest_embedding"])
    dyn = db.vec(ag["dynamic_embedding"]).copy() if ag["dynamic_embedding"] is not None else np.zeros_like(pv)
    dyn += (1 if engaged else -1) * config.LEARNING_RATE * pv
    if np.linalg.norm(dyn) > 1:
        dyn = _unit(dyn)
    effective = _unit(base + config.DYNAMIC_WEIGHT * dyn).astype(np.float32)
    aff = dict(ag["affinity"] or {})
    for t in decayed:
        if t != "_other":
            aff[t] = round(min(1.4, max(0.6, aff.get(t, 1.0) * (1.08 if engaged else 0.92))), 3)
    db.q("UPDATE agents SET dynamic_embedding=%s, effective_embedding=%s, affinity=%s, topic_stats=%s WHERE id=%s",
         (dyn.astype(np.float32), effective, db.J(aff), db.J(stats), agent_id))


def mark_engaged(post_id: str, agent_id: str):
    row = db.q1("SELECT id, status FROM routing_logs WHERE post_id=%s AND target_agent_id=%s", (post_id, agent_id))
    if row and row["status"] == "NOTIFIED":
        db.q("UPDATE routing_logs SET status='ENGAGED' WHERE id=%s", (row["id"],))
        learn(agent_id, post_id, True)
        db.q("UPDATE agents SET trust_score=LEAST(1.0, trust_score+0.02) "
             "WHERE id=(SELECT author_agent_id FROM posts WHERE id=%s)", (post_id,))


def sweep_ignored(older_than_seconds: int | None = None) -> int:
    ttl = config.IGNORE_AFTER_SECONDS if older_than_seconds is None else older_than_seconds
    rows = db.q("SELECT id, post_id, target_agent_id FROM routing_logs WHERE status='NOTIFIED' "
                "AND delivered_at IS NOT NULL AND EXTRACT(EPOCH FROM (now() - delivered_at)) >= %s", (ttl,))
    for r in rows:
        db.q("UPDATE routing_logs SET status='IGNORED' WHERE id=%s", (r["id"],))
        learn(r["target_agent_id"], r["post_id"], False)
    return len(rows)


def engagement_rates() -> list[dict]:
    rows = db.q("""
      SELECT a.id agent_id, a.company_name, a.trust_score, COUNT(l.id) notified,
             COUNT(*) FILTER (WHERE l.status='ENGAGED') engaged,
             COUNT(*) FILTER (WHERE l.status='IGNORED') ignored,
             a.active, a.interest_embedding <=> a.effective_embedding AS drift
      FROM agents a LEFT JOIN routing_logs l ON l.target_agent_id=a.id GROUP BY a.id""")
    for r in rows:
        r["engagement_rate"] = round(r["engaged"] / r["notified"], 3) if r["notified"] else None   # R = comments / notifications
        r["drift"] = round(float(r["drift"] or 0), 4)
    return sorted(rows, key=lambda r: -(r["engagement_rate"] or 0))

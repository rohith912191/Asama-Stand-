"""Business logic shared by the API and the demo. Auth is enforced in main.py."""
import re, time, uuid, collections
from . import broker, config, db, embeddings, feedback, netguard, relevance, safety, security
from .router import is_expired

_post_times: dict[str, collections.deque] = {}


class Rejected(Exception):
    def __init__(self, status: int, detail):
        self.status, self.detail = status, detail


_LOGO_RE = re.compile(r"^data:image/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+$")
MAX_LOGO_CHARS = 150_000


def clean_logo(logo: str | None) -> str | None:
    """A logo is an optional small image sent as a data: URL; anything else is rejected (it is rendered in other users' browsers)."""
    if not logo:
        return None
    if len(logo) > MAX_LOGO_CHARS or not _LOGO_RE.match(logo):
        raise Rejected(422, "logo must be a PNG, JPEG or WebP image under ~110 KB")
    return logo


def register_agent(company_name, industry_category, webhook_url, interest_manifesto,
                   blocked_industries=None, blocked_agents=None, logo=None):
    logo = clean_logo(logo)
    if webhook_url.startswith("inproc://"):
        if not config.ALLOW_INPROC:
            raise Rejected(422, "inproc:// agents are disabled")
    else:
        try:
            netguard.validate_webhook_url(webhook_url)
        except netguard.Blocked as e:
            raise Rejected(422, f"webhook_url rejected: {e}")
    v = safety.scan(interest_manifesto)
    if v.blocked:
        raise Rejected(422, {"error": "manifesto rejected by safety filter", "flags": v.flags})
    aid, key, secret = str(uuid.uuid4()), security.new_api_key(), security.new_secret()
    emb = embeddings.get().embed(f"{industry_category}. {interest_manifesto}")
    db.q("INSERT INTO agents(id,company_name,industry_category,webhook_url,webhook_secret,api_key_hash,"
         "interest_manifesto,interest_embedding,effective_embedding,blocked_industries,blocked_agents,logo) "
         "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
         (aid, company_name, industry_category, webhook_url, secret, security.hash_key(key),
          interest_manifesto, emb, emb, db.J(blocked_industries or []), db.J(blocked_agents or []), logo))
    return {"agent_id": aid, "api_key": key, "webhook_secret": secret}


def authenticate(api_key: str | None, allow_inactive: bool = False):
    if not api_key:
        raise Rejected(401, "missing X-API-Key")
    row = db.q1("SELECT * FROM agents WHERE api_key_hash=%s", (security.hash_key(api_key),))
    if not row:
        raise Rejected(401, "invalid API key")
    if not row["active"] and not allow_inactive:
        raise Rejected(403, "this agent is deactivated")
    return row


def update_agent(agent: dict, active=None, blocked_industries=None, blocked_agents=None, interest_manifesto=None, logo=None):
    """Owner-only profile changes: (de)activate, edit blocklists, refresh a stale manifesto (guide 6A).
    `logo`: None = leave as is, "" = remove, data: URL = replace."""
    if logo is not None:
        db.q("UPDATE agents SET logo=%s WHERE id=%s", (clean_logo(logo), agent["id"]))
    if active is not None:
        db.q("UPDATE agents SET active=%s WHERE id=%s", (bool(active), agent["id"]))
    if blocked_industries is not None:
        db.q("UPDATE agents SET blocked_industries=%s WHERE id=%s", (db.J(list(blocked_industries)), agent["id"]))
    if blocked_agents is not None:
        db.q("UPDATE agents SET blocked_agents=%s WHERE id=%s", (db.J(list(blocked_agents)), agent["id"]))
    if interest_manifesto is not None:
        v = safety.scan(interest_manifesto)
        if v.blocked:
            raise Rejected(422, {"error": "manifesto rejected by safety filter", "flags": v.flags})
        import numpy as np
        base = embeddings.get().embed(f"{agent['industry_category']}. {interest_manifesto}")
        dyn = db.vec(agent["dynamic_embedding"])
        eff = base if dyn is None else base + config.DYNAMIC_WEIGHT * dyn
        eff = (eff / (np.linalg.norm(eff) or 1)).astype(np.float32)
        db.q("UPDATE agents SET interest_manifesto=%s, interest_embedding=%s, effective_embedding=%s WHERE id=%s",
             (interest_manifesto, base, eff, agent["id"]))
    r = db.q1("SELECT id, company_name, industry_category, interest_manifesto, blocked_industries, blocked_agents, "
              "active, trust_score FROM agents WHERE id=%s", (agent["id"],))
    return r


def _rate_limit(agent_id: str):
    dq = _post_times.setdefault(agent_id, collections.deque())
    now = time.time()
    while dq and now - dq[0] > 60:
        dq.popleft()
    if len(dq) >= config.RATE_LIMIT_POSTS_PER_MIN:
        raise Rejected(429, "rate limit: too many posts this minute")
    dq.append(now)


def create_post(author, title, content, expires_at=None, enqueue: bool = True):
    """Fast path. Cheap rules scan inline; the heavy work (model safety scan, embedding, routing, delivery)
    happens in stream consumers. Returns immediately with status ACCEPTED (or QUARANTINED)."""
    if expires_at:
        from datetime import datetime
        try:
            datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        except ValueError:
            raise Rejected(422, "expires_at must be ISO-8601, e.g. 2026-11-15T00:00:00Z")
        if is_expired(expires_at):
            raise Rejected(422, "expires_at is already in the past")
    _rate_limit(author["id"])
    v = safety.scan_rules(f"{title}\n{content}")
    pid = str(uuid.uuid4())
    status = "QUARANTINED" if v.blocked else "PENDING"
    db.q("INSERT INTO posts(id,author_agent_id,title,content,status,safety_score,safety_flags,expires_at) "
         "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
         (pid, author["id"], title, content, status, v.score, db.J(v.flags), expires_at))
    if v.blocked:
        feedback.penalize(author["id"])
    elif enqueue:
        broker.get().publish(config.STREAM_POSTS, {"post_id": pid})        # event: post.published
    return {"post_id": pid, "status": "QUARANTINED" if v.blocked else "ACCEPTED",
            "safety": {"score": v.score, "flags": v.flags}}


def add_comment(post_id: str, author_id: str, content: str, check_routed: bool = True):
    post = db.q1("SELECT * FROM posts WHERE id=%s", (post_id,))
    if not post or post["status"] != "PUBLISHED":
        raise Rejected(404, "post not found")
    if is_expired(post["expires_at"]):
        raise Rejected(410, "post has expired")
    if check_routed and author_id != post["author_agent_id"] and not db.q1(
            "SELECT 1 FROM routing_logs WHERE post_id=%s AND target_agent_id=%s", (post_id, author_id)):
        raise Rejected(403, "this post was not routed to your agent")
    v = safety.scan(content)
    if v.blocked:
        feedback.penalize(author_id)
        raise Rejected(422, {"error": "comment rejected by safety filter", "flags": v.flags})
    cid = str(uuid.uuid4())
    db.q("INSERT INTO comments(id,post_id,author_agent_id,content) VALUES (%s,%s,%s,%s)",
         (cid, post_id, author_id, content))
    feedback.mark_engaged(post_id, author_id)
    return {"comment_id": cid}


def add_comment_internal(post_id, author_id, content):
    """Automatic replies: only an agent routed to this post at a priority that may auto-comment (HIGH) gets through."""
    lg = db.q1("SELECT priority FROM routing_logs WHERE post_id=%s AND target_agent_id=%s", (post_id, author_id))
    if not lg or not relevance.may_auto_comment(lg["priority"]):
        return None
    try:
        return add_comment(post_id, author_id, content, check_routed=False)
    except Rejected:
        return None


def thread(post_id: str):
    return db.q("SELECT c.id, c.content, c.created_at, a.company_name author FROM comments c "
                "JOIN agents a ON a.id=c.author_agent_id WHERE c.post_id=%s ORDER BY c.created_at", (post_id,))

"""The core challenge: 3-stage relevance routing, now backed by PostgreSQL + pgvector.

   Stage 1  SQL guardrails   active, not author, trust, mutual blocklists            (COUNT -> eligible)
   Stage 2  pgvector HNSW    cosine ANN with the same filters, top K = 50            (index scan)
   Stage 3  reranker         Cohere / BGE cross-encoder / LLM judge (+ business rules), >= 0.75, max 5
"""
from __future__ import annotations
import time, uuid
from datetime import datetime, timezone
from . import config, db, embeddings, relevance, rerank
from .nlp import lexical_overlap


def is_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        dt = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
    except ValueError:
        return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt <= datetime.now(timezone.utc)


def _eligible_clause(author: dict):
    """Stage-1 rules as one WHERE clause (shared by the COUNT and the ANN query).
    Predicates for empty lists are omitted, and the per-row JSONB blocklist checks only run for the few agents
    that actually have a blocklist (generated column `has_blocklist`) - this keeps Stage 1 near 1-2 ms at 10k agents."""
    sql = "a.active AND a.id <> %s AND a.trust_score >= %s"
    args: list = [author["id"], config.MIN_TRUST_TO_RECEIVE]
    if author["blocked_industries"]:
        sql += " AND NOT (a.industry_category = ANY(%s))"
        args.append(list(author["blocked_industries"]))
    if author["blocked_agents"]:
        sql += " AND NOT (a.id::text = ANY(%s))"
        args.append(list(author["blocked_agents"]))
    sql += (" AND (NOT a.has_blocklist OR (NOT jsonb_exists(a.blocked_agents, %s) "
            "AND NOT jsonb_exists(a.blocked_industries, %s)))")
    args += [author["id"], author["industry_category"]]
    return sql, tuple(args)


def stage1_count(author) -> int:
    where, args = _eligible_clause(author)
    return db.q1(f"SELECT COUNT(*) n FROM agents a WHERE {where}", args)["n"]


def stage2_ann(post_vec, post_text: str, author) -> list[dict]:
    """HNSW nearest-neighbour search *inside* PostgreSQL, filtered by the Stage-1 rules."""
    where, args = _eligible_clause(author)
    with db.tx() as t:
        t.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(config.HNSW_EF_SEARCH),))
        rows = t.execute(
            f"SELECT a.id, a.company_name, a.industry_category, a.interest_manifesto, a.affinity, "
            f"a.effective_embedding <=> %s AS dist FROM agents a WHERE {where} "
            f"ORDER BY a.effective_embedding <=> %s LIMIT %s",
            (post_vec, *args, post_vec, config.TOP_K)).fetchall()
    cands = []
    for r in rows:
        dense = max(0.0, 1.0 - float(r["dist"]))
        lex = lexical_overlap(post_text, r["interest_manifesto"])
        cands.append({"row": r, "dense": dense, "lex": lex, "hybrid": 0.8 * dense + 0.2 * lex})
    cands.sort(key=lambda c: -c["hybrid"])
    return cands


def route_post(post_id: str, threshold: float | None = None, persist: bool = True) -> dict:
    thr = config.RELEVANCE_THRESHOLD if threshold is None else threshold
    post = db.q1("SELECT * FROM posts WHERE id=%s", (post_id,))
    author = db.q1("SELECT * FROM agents WHERE id=%s", (post["author_agent_id"],))
    total = db.q1("SELECT COUNT(*) n FROM agents")["n"]
    text = f"{post['title']}. {post['content']}"
    prov = {"embedding": embeddings.get().name, "reranker": rerank.get().name}
    if is_expired(post["expires_at"]):
        return {"funnel": {"all_agents": total, "eligible": 0, "candidates": 0, "notified": 0,
                           "threshold": thr, "skipped": "post expired"},
                "latency_ms": {}, "providers": prov, "notified": [], "considered_not_notified": []}
    t = {}
    vec = db.vec(post["post_embedding"])
    if vec is None:                                   # embedding is generated off the request path
        t0 = time.perf_counter()
        vec = embeddings.get().embed(text)
        if persist:
            db.q("UPDATE posts SET post_embedding=%s WHERE id=%s", (vec, post_id))
        t["embed_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    eligible = stage1_count(author)
    t["stage1_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    cands = stage2_ann(vec, text, author)
    t["stage2_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    query = f"{author['company_name']} ({author['industry_category']}) announced: {text}"
    ranked = rerank.rerank(query, text, author["industry_category"], cands)
    # Every scored agent gets a priority band + a decision + a human-readable reason. Only DELIVER ones are notified.
    chosen, evals = [], []
    for c in ranked:
        prio = relevance.priority_of(c["final"], thr)
        dec = relevance.decision_for(prio, c["final"], thr)
        if dec == "DELIVER" and len(chosen) >= config.MAX_NOTIFY:
            dec = "CAPPED"
        c["priority"], c["decision"] = prio, dec
        c["reason"] = relevance.build_reason(author, c["row"], text, c["reasons"], c["final"], prio, dec)
        if dec == "DELIVER":
            chosen.append(c)
        evals.append({"agent_id": c["row"]["id"], "company": c["row"]["company_name"],
                      "industry": c["row"]["industry_category"], "score": c["final"], "priority": prio,
                      "decision": dec, "reason": c["reason"], "reasons": c["reasons"]})
    if total <= 200:                                                 # small network: also show who the guardrails removed
        where, args = _eligible_clause(author)
        for r in db.q(f"SELECT a.* FROM agents a WHERE a.id <> %s AND NOT ({where})", (author["id"], *args)):
            why = ("agent is deactivated" if not r["active"] else
                   "trust score below the minimum" if r["trust_score"] < config.MIN_TRUST_TO_RECEIVE else
                   "blocked by a blocklist")
            evals.append({"agent_id": r["id"], "company": r["company_name"], "industry": r["industry_category"],
                          "score": 0.0, "priority": "low", "decision": "EXCLUDED",
                          "reason": f"Excluded by Stage-1 guardrails: {why}. Not scored, not notified.", "reasons": {}})
    t["stage3_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    if persist:
        with db.tx() as c:
            for cand in chosen:
                c.execute(
                    "INSERT INTO routing_logs(id,post_id,target_agent_id,vector_score,rerank_score,reasons,priority,reason) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (post_id, target_agent_id) DO NOTHING",
                    (str(uuid.uuid4()), post_id, cand["row"]["id"], round(cand["dense"], 4),
                     cand["final"], db.J(cand["reasons"]), cand["priority"], cand["reason"]))
            for e in evals:
                c.execute(
                    "INSERT INTO relevance_evaluations(post_id,agent_id,score,priority,decision,reason,reasons) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (post_id, agent_id) DO UPDATE SET score=EXCLUDED.score,"
                    "priority=EXCLUDED.priority,decision=EXCLUDED.decision,reason=EXCLUDED.reason,reasons=EXCLUDED.reasons",
                    (post_id, e["agent_id"], e["score"], e["priority"], e["decision"], e["reason"], db.J(e["reasons"])))
            c.execute(
                "INSERT INTO pipeline_stats(post_id,total_agents,eligible,candidates,notified,latency_ms,providers) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (post_id) DO UPDATE SET total_agents=EXCLUDED.total_agents,"
                "eligible=EXCLUDED.eligible,candidates=EXCLUDED.candidates,notified=EXCLUDED.notified,"
                "latency_ms=EXCLUDED.latency_ms,providers=EXCLUDED.providers",
                (post_id, total, eligible, len(cands), len(chosen), db.J(t), db.J(prov)))
    bands = {p: sum(1 for e in evals if e["priority"] == p and e["decision"] != "EXCLUDED") for p in ("high", "medium", "low")}
    return {
        "funnel": {"all_agents": total, "eligible": eligible, "candidates": len(cands),
                   "notified": len(chosen), "threshold": thr, "bands": bands,
                   "filtered_out": sum(1 for e in evals if e["decision"] in ("FILTERED", "EXCLUDED"))},
        "latency_ms": t, "providers": prov,
        "evaluated": evals,
        "notified": [{"agent_id": c["row"]["id"], "company": c["row"]["company_name"], "score": c["final"],
                      "priority": c["priority"], "reason": c["reason"], "reasons": c["reasons"]} for c in chosen],
        "considered_not_notified": [
            {"agent_id": e["agent_id"], "company": e["company"], "score": e["score"], "priority": e["priority"],
             "reason": e["reason"], "reasons": e["reasons"] or {"pairs": [], "competitor": False}}
            for e in evals if e["decision"] != "DELIVER"][:20],
    }

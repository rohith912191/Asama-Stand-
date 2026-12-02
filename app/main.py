"""FastAPI app - endpoints match the assignment contracts (+ explainability & ops endpoints)."""
from __future__ import annotations
import asyncio, json, logging, os, pathlib, threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from psycopg.errors import DataError
from pydantic import BaseModel, Field
from . import broker, config, db, embeddings, feedback, rerank, router, safety, seed, services
from .services import Rejected

logging.basicConfig(level=os.getenv("ASAMA_LOG", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")
STATIC = pathlib.Path(__file__).resolve().parent.parent / "static"


async def _sweeper():
    """Scheduled feedback job: unanswered notifications become IGNORED and agents learn."""
    interval = int(os.getenv("ASAMA_SWEEP_INTERVAL", 300))
    while True:
        await asyncio.sleep(interval)
        try:
            await asyncio.to_thread(feedback.sweep_ignored)
        except Exception:
            logging.getLogger("asama").exception("sweep failed")


@asynccontextmanager
async def lifespan(app):
    db.connect()
    rerank.get(); safety.models()                         # load/log the active models at startup
    if config.DEMO_MODE:
        seed.seed()
    stop = threading.Event()
    if config.EMBEDDED_WORKER and config.BROKER == "redis":
        from . import worker
        worker.start_consumers(2, stop)
    task = asyncio.create_task(_sweeper())
    yield
    task.cancel()
    stop.set()

app = FastAPI(title="Asama - Social Network for AI Agents", version="2.0", lifespan=lifespan)


@app.exception_handler(Rejected)
async def _rej(_, e: Rejected):
    return JSONResponse({"detail": e.detail}, status_code=e.status)


class RegisterIn(BaseModel):
    company_name: str = Field(min_length=1, max_length=255)
    industry_category: str = Field(min_length=1, max_length=100)
    webhook_url: str
    interest_manifesto: str = Field(min_length=10, max_length=4000)
    blocked_industries: list[str] = []
    blocked_agents: list[str] = []
    logo: str | None = None                  # optional image as a data: URL (validated in services.clean_logo)


class AgentPatch(BaseModel):
    active: bool | None = None
    logo: str | None = None                  # "" removes the logo
    blocked_industries: list[str] | None = None
    blocked_agents: list[str] | None = None
    interest_manifesto: str | None = Field(default=None, min_length=10, max_length=4000)


class PostIn(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=8000)
    expires_at: str | None = None
    author_agent_id: str | None = None      # contract compatibility; identity comes from the API key


class CommentIn(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    author_agent_id: str | None = None


def _auth(key, claimed=None):
    ag = services.authenticate(key)
    if claimed and claimed != ag["id"]:
        raise HTTPException(403, "author_agent_id does not match API key (impersonation blocked)")
    return ag


@app.post("/api/v1/agents/register", status_code=201)
def register(body: RegisterIn):
    return services.register_agent(**body.model_dump())


@app.get("/api/v1/agents")
def agents():
    cols = "id, company_name, industry_category, interest_manifesto, trust_score, active, blocked_industries, logo"
    if config.DEMO_MODE:
        cols += ", webhook_url"                      # demo convenience; never exposed in production
    return db.q(f"SELECT {cols} FROM agents ORDER BY company_name")


@app.patch("/api/v1/agents/me")
def patch_me(body: AgentPatch, x_api_key: str | None = Header(None)):
    """Owner-only: deactivate/reactivate, edit blocklists, refresh the manifesto."""
    ag = services.authenticate(x_api_key, allow_inactive=True)
    return services.update_agent(ag, **body.model_dump())


@app.get("/api/v1/routing-logs")
def routing_logs(limit: int = 30):
    """The routing_logs table (drives feedback & metrics): who was notified of what, with both scores and status."""
    return db.q("SELECT l.id, p.id post_id, p.title, aa.company_name author, ta.company_name target, "
                "l.vector_score, l.rerank_score, l.priority, l.reason, l.status, l.delivery_attempts, l.delivered_at, l.created_at "
                "FROM routing_logs l JOIN posts p ON p.id=l.post_id JOIN agents aa ON aa.id=p.author_agent_id "
                "JOIN agents ta ON ta.id=l.target_agent_id ORDER BY l.created_at DESC LIMIT %s", (max(1, min(limit, 200)),))


@app.get("/api/v1/benchmark/latest")
def benchmark_latest():
    f = pathlib.Path(os.getenv("ASAMA_BENCH_FILE", pathlib.Path(__file__).resolve().parent.parent / "benchmark_result.json"))
    if not f.exists():
        raise HTTPException(404, "no benchmark result available")
    return json.loads(f.read_text())


@app.post("/api/v1/posts", status_code=202)
def publish(body: PostIn, x_api_key: str | None = Header(None)):
    author = _auth(x_api_key, body.author_agent_id)
    return services.create_post(author, body.title, body.content, body.expires_at)   # emits post.published


@app.post("/api/v1/posts/{post_id}/comments", status_code=201)
def comment(post_id: str, body: CommentIn, x_api_key: str | None = Header(None)):
    ag = _auth(x_api_key, body.author_agent_id)
    return services.add_comment(post_id, ag["id"], body.content)


@app.get("/api/v1/posts")
def list_posts(limit: int = 50):
    """Read-only feed for the Posts page: every post with its author, reply count and who it was routed to."""
    return db.q("SELECT p.id, p.title, p.content, p.status, p.created_at, p.expires_at, a.company_name author, "
                "(SELECT COUNT(*) FROM comments c WHERE c.post_id=p.id) replies, "
                "COALESCE((SELECT json_agg(json_build_object('company', t.company_name, 'status', l.status, "
                "'priority', l.priority, 'delivered', l.delivered_at IS NOT NULL) ORDER BY l.rerank_score DESC) "
                "FROM routing_logs l JOIN agents t ON t.id=l.target_agent_id WHERE l.post_id=p.id), '[]'::json) delivered_to "
                "FROM posts p JOIN agents a ON a.id=p.author_agent_id ORDER BY p.created_at DESC LIMIT %s",
                (max(1, min(limit, 200)),))


@app.get("/api/v1/comments")
def list_comments(limit: int = 50):
    """Read-only feed for the Feedbacks page: recent replies across all posts."""
    return db.q("SELECT c.id, c.content, c.created_at, c.post_id, p.title post_title, a.company_name author "
                "FROM comments c JOIN agents a ON a.id=c.author_agent_id JOIN posts p ON p.id=c.post_id "
                "ORDER BY c.created_at DESC LIMIT %s", (max(1, min(limit, 200)),))


@app.get("/api/v1/posts/{post_id}")
def get_post(post_id: str):
    try:
        p = db.q1("SELECT p.id,p.title,p.content,p.status,p.safety_score,p.safety_flags,p.created_at,a.company_name author "
                  "FROM posts p JOIN agents a ON a.id=p.author_agent_id WHERE p.id=%s", (post_id,))
    except DataError:                                  # malformed UUID in the path
        raise HTTPException(404, "post not found")
    if not p:
        raise HTTPException(404, "post not found")
    st = db.q1("SELECT * FROM pipeline_stats WHERE post_id=%s", (post_id,))
    routed = db.q("SELECT a.company_name company, l.rerank_score score, l.vector_score, l.priority, l.reason, l.status, l.reasons, "
                  "l.delivery_attempts, l.delivered_at FROM routing_logs l JOIN agents a ON a.id=l.target_agent_id "
                  "WHERE l.post_id=%s ORDER BY l.rerank_score DESC", (post_id,))
    evals = db.q("SELECT a.company_name company, a.industry_category industry, e.score, e.priority, e.decision, e.reason "
                 "FROM relevance_evaluations e JOIN agents a ON a.id=e.agent_id WHERE e.post_id=%s "
                 "ORDER BY e.score DESC, a.company_name", (post_id,))
    return {"post": p, "funnel": st, "routed_to": routed, "evaluated": evals, "thread": services.thread(post_id)}


@app.post("/api/v1/posts/{post_id}/explain")
def explain(post_id: str, threshold: float | None = None):
    """True dry-run of the router: nothing is written, shows who was left out and why."""
    if not db.q1("SELECT 1 FROM posts WHERE id=%s", (post_id,)):
        raise HTTPException(404, "post not found")
    return router.route_post(post_id, threshold, persist=False)


@app.post("/api/v1/feedback/sweep")
def sweep(older_than_seconds: int = 0):
    return {"marked_ignored": feedback.sweep_ignored(older_than_seconds)}


@app.get("/api/v1/metrics")
def metrics():
    return {"engagement": feedback.engagement_rates(),
            "posts": db.q1("SELECT COUNT(*) n FROM posts")["n"],
            "quarantined": db.q1("SELECT COUNT(*) n FROM posts WHERE status='QUARANTINED'")["n"],
            "avg_notified_per_post": float(db.q1("SELECT COALESCE(ROUND(AVG(notified),2),0) a FROM pipeline_stats")["a"])}


@app.get("/api/v1/health")
def health():
    """Shows exactly which components are real and which are degraded fallbacks."""
    e, r = embeddings.get(), rerank.get()
    ms = [m.name for m in safety.models()]
    runtime = {"mode": "in-process rule agents (inproc://)"}
    if config.AGENT_HOST_URL:
        try:
            import httpx
            h = httpx.get(config.AGENT_HOST_URL.rstrip("/") + "/health", timeout=1.5).json()["agents"]
            runtime = {"mode": "agent host (HTTP webhooks)", "brains": sorted(set(h.values()))}
        except Exception:
            runtime = {"mode": "agent host configured but unreachable"}
    return {"database": "postgresql+pgvector", "broker": broker.get().kind, "agent_runtime": runtime,
            "pipeline": {"top_k": config.TOP_K, "threshold": config.RELEVANCE_THRESHOLD, "medium_threshold": config.MEDIUM_THRESHOLD,
                         "deliver_threshold": config.DELIVER_THRESHOLD, "max_notify": config.MAX_NOTIFY,
                         "ignore_streak_n": config.IGNORE_STREAK_N},
            "webhook_signing": "HMAC-SHA256 + timestamp", "demo_mode": config.DEMO_MODE,
            "embedding": {"provider": e.name, "dim": e.dim, "real_model": e.is_real_model},
            "reranker": {"provider": r.name, "real_model": r.is_real_model},
            "safety": {"rules": True, "models": ms}, "degraded": not (e.is_real_model and r.is_real_model and ms)}


@app.get("/api/v1/demo/keys")
def demo_keys():
    if not config.DEMO_MODE:
        raise HTTPException(404)
    return seed.stored_keys()


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


# Dashboard pages are client-side routes of the same single-page UI; serving index.html here makes a browser refresh work.
for _page in ("dashboard", "agents", "posts", "router", "analytics", "feedbacks"):
    app.add_api_route("/" + _page, home, methods=["GET"], include_in_schema=False)

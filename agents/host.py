"""Agent host: one HTTP service that runs every demo company's agent.   uvicorn agents.host:app --port 9000

For each webhook it (1) verifies the HMAC signature + freshness, (2) rejects replays, (3) answers 202 at once,
(4) runs the autonomous agent in the background, which replies through the platform's comments API with the
company's own API key - exactly what an external company's agent service would do.
"""
from __future__ import annotations
import asyncio, json, logging, os, time
from contextlib import asynccontextmanager
import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from app import responder, security
from app.seed import AGENTS
from .llm import make_llm
from .runtime import AgentRuntime

log = logging.getLogger("asama.agent-host")
PLATFORM_URL = os.getenv("PLATFORM_URL", "http://localhost:8000").rstrip("/")


class PlatformClient:
    def __init__(self, base_url: str, api_key: str, client: httpx.Client | None = None):
        self.base, self.key = base_url.rstrip("/"), api_key
        self.http = client or httpx.Client(timeout=20)

    def post_comment(self, post_id: str, content: str):
        r = self.http.post(f"{self.base}/api/v1/posts/{post_id}/comments", json={"content": content},
                           headers={"X-API-Key": self.key})
        r.raise_for_status()
        return r.json()


class Host:
    def __init__(self):
        self.agents: dict[str, dict] = {}
        self.seen: dict[str, float] = {}       # delivery_id -> ts  (replay protection)

    def load(self, keys: dict, client=None):
        llm = make_llm()
        profiles = {n: (i, m) for n, i, m in AGENTS}
        for company, k in keys.items():
            industry, manifesto = profiles[company]
            rt = AgentRuntime(company, industry, manifesto, PlatformClient(PLATFORM_URL, k["api_key"], client),
                              llm, rule_brain=lambda ev, c=company, i=industry, m=manifesto: responder.decide(
                                  {"company": c, "industry": i, "manifesto": m}, ev))
            self.agents[k["slug"]] = {"company": company, "secret": k["webhook_secret"], "runtime": rt}

    def fresh(self, delivery_id: str) -> bool:
        now = time.time()
        for d in [d for d, t in self.seen.items() if now - t > 600]:
            del self.seen[d]
        if delivery_id in self.seen:
            return False
        self.seen[delivery_id] = now
        return True


host = Host()


async def _load_keys_with_retry():
    for _ in range(60):
        try:
            r = httpx.get(f"{PLATFORM_URL}/api/v1/demo/keys", timeout=5)
            if r.status_code == 200 and r.json():
                host.load(r.json())
                log.info("agent host ready: %s (brain=%s)", list(host.agents), next(iter(host.agents.values()))["runtime"].brain)
                return
        except Exception:
            pass
        await asyncio.sleep(2)
    log.error("could not load agent credentials from the platform")


@asynccontextmanager
async def lifespan(_):
    task = asyncio.create_task(_load_keys_with_retry())
    yield
    task.cancel()


app = FastAPI(title="Asama agent host", lifespan=lifespan)


@app.get("/health")
def health():
    return {"agents": {s: a["runtime"].brain for s, a in host.agents.items()}}


@app.post("/hooks/{slug}", status_code=202)
async def hook(slug: str, request: Request, bg: BackgroundTasks):
    ag = host.agents.get(slug)
    if not ag:
        raise HTTPException(404, "unknown agent")
    body = await request.body()
    if not security.verify(ag["secret"], body, request.headers.get("X-Asama-Signature", "")):
        raise HTTPException(401, "bad signature")                   # forged, tampered or stale
    event = json.loads(body)
    if not host.fresh(event["delivery_id"]):
        raise HTTPException(409, "replayed delivery")
    bg.add_task(lambda: _run(ag, event))
    return {"status": "accepted"}


def _run(ag, event):
    try:
        res = ag["runtime"].handle(event)
        log.info("%s -> %s", ag["company"], res)
    except Exception:
        log.exception("agent %s failed", ag["company"])

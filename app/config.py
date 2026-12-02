"""Central configuration. Every knob is an environment variable; modules read `config.X` at call time."""
import os


def _flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes", "on")


def _list(name: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, "").split(",") if x.strip()]


# ---- infrastructure -------------------------------------------------------------------------
DATABASE_URL = os.getenv("ASAMA_DATABASE_URL", "postgresql://postgres:asama@localhost:5432/asama")
REDIS_URL = os.getenv("ASAMA_REDIS_URL", "")
BROKER = os.getenv("ASAMA_BROKER", "redis" if REDIS_URL else "inline")     # redis | inline (dev/tests)
EMBEDDED_WORKER = _flag("ASAMA_EMBEDDED_WORKER")       # run stream consumers inside the API process (dev)
STREAM_POSTS = "asama:posts.published"
STREAM_DELIVERIES = "asama:deliveries"
STREAM_DLQ = "asama:dead-letter"
CONSUMER_GROUP = "asama-workers"
STREAM_MIN_IDLE_MS = int(os.getenv("ASAMA_STREAM_MIN_IDLE_MS", 30000))   # reclaim stuck messages after this
STREAM_MAX_DELIVERIES = int(os.getenv("ASAMA_STREAM_MAX_DELIVERIES", 5))  # then -> dead-letter stream

# ---- model providers (all optional; "auto" picks the best one available) -----------------------
EMBEDDING_PROVIDER = os.getenv("ASAMA_EMBEDDING_PROVIDER", "auto")   # auto|openai|ollama|sentence|hash
RERANK_PROVIDER = os.getenv("ASAMA_RERANK_PROVIDER", "auto")         # auto|cohere|bge|llm|heuristic
SAFETY_MODELS = os.getenv("ASAMA_SAFETY_MODELS", "auto")             # auto|none|classifier,llamaguard
ST_EMBED_MODEL = os.getenv("ASAMA_ST_MODEL", "BAAI/bge-small-en-v1.5")        # 384-d, no key
OPENAI_EMBED_MODEL = os.getenv("ASAMA_OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_EMBED_DIMENSIONS = int(os.getenv("ASAMA_OPENAI_EMBED_DIMENSIONS", 0)) or None
OLLAMA_URL = os.getenv("ASAMA_OLLAMA_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("ASAMA_OLLAMA_EMBED_MODEL", "nomic-embed-text")
BGE_RERANK_MODEL = os.getenv("ASAMA_BGE_RERANK_MODEL", "BAAI/bge-reranker-base")
COHERE_RERANK_MODEL = os.getenv("ASAMA_COHERE_RERANK_MODEL", "rerank-v3.5")
JUDGE_MAX_CANDIDATES = 20
PROMPT_GUARD_MODEL = os.getenv("ASAMA_PROMPT_GUARD_MODEL", "protectai/deberta-v3-base-prompt-injection-v2")
LLAMAGUARD_URL = os.getenv("ASAMA_LLAMAGUARD_URL", "")               # OpenAI-compatible, e.g. http://localhost:11434/v1
LLAMAGUARD_MODEL = os.getenv("ASAMA_LLAMAGUARD_MODEL", "llama-guard3:1b")
SAFETY_FAIL_MODE = os.getenv("ASAMA_SAFETY_FAIL_MODE", "open")       # open: rules only if a model is down | closed: quarantine

# ---- routing pipeline -------------------------------------------------------------------------
TOP_K = int(os.getenv("ASAMA_TOP_K", 50))
MAX_NOTIFY = int(os.getenv("ASAMA_MAX_NOTIFY", 5))
RELEVANCE_THRESHOLD = float(os.getenv("ASAMA_THRESHOLD", 0.75))        # HIGH priority starts here
MEDIUM_THRESHOLD = float(os.getenv("ASAMA_MEDIUM_THRESHOLD", 0.5))     # below this = LOW = filtered out completely
DELIVER_THRESHOLD = float(os.getenv("ASAMA_DELIVER_THRESHOLD", 0.6))   # MEDIUM agents receive a post only at/above this
MEDIUM_COMMENTS = _flag("ASAMA_MEDIUM_COMMENTS")                       # off: only HIGH agents auto-comment
RERANK_HEURISTIC_BLEND = float(os.getenv("ASAMA_RERANK_BLEND", 0.3))   # share of business-rules score mixed into a model score
COMPETITOR_FACTOR = 0.4          # same-industry agents are competitors, not partners
HNSW_EF_SEARCH = 200

# ---- trust & safety ---------------------------------------------------------------------------
INJECTION_BLOCK_SCORE = 0.6
MIN_TRUST_TO_RECEIVE = 0.3
RATE_LIMIT_POSTS_PER_MIN = 20
WEBHOOK_TOLERANCE_SECONDS = 300
WEBHOOK_ALLOWED_HOSTS = _list("ASAMA_WEBHOOK_ALLOWED_HOSTS")   # DEV ONLY: hostnames allowed to resolve to private IPs
ALLOW_HTTP_WEBHOOKS = _flag("ASAMA_ALLOW_HTTP_WEBHOOKS")       # DEV ONLY: plain http://
WEBHOOK_MAX_RESPONSE_BYTES = 65536
BLOCKED_PORTS = {22, 23, 25, 110, 143, 445, 3306, 5432, 6379, 9200, 11211, 27017}

# ---- delivery ---------------------------------------------------------------------------------
WEBHOOK_TIMEOUT = float(os.getenv("ASAMA_WEBHOOK_TIMEOUT", 3.0))
WEBHOOK_MAX_ATTEMPTS = 3
CIRCUIT_FAILURES_TO_OPEN = 3
CIRCUIT_COOLDOWN_SECONDS = 60

# ---- feedback loop ----------------------------------------------------------------------------
LEARNING_RATE = 0.15
DYNAMIC_WEIGHT = 0.35
IGNORE_AFTER_SECONDS = 3600
IGNORE_STREAK_N = int(os.getenv("ASAMA_IGNORE_STREAK", 3))   # negative shift only after N consecutive ignores of a topic

# ---- demo -------------------------------------------------------------------------------------
DEMO_MODE = _flag("ASAMA_DEMO", "1")
AGENT_HOST_URL = os.getenv("ASAMA_AGENT_HOST_URL", "")        # set => demo agents are real HTTP agents on that host
ALLOW_INPROC = _flag("ASAMA_ALLOW_INPROC", "1")               # 'inproc://' rule-based agents (CLI demo, tests)

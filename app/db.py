"""PostgreSQL + pgvector.

* psycopg3 connection pool; pgvector's numpy adapter registered on every connection.
* Embedding columns are vector(<dim>) where <dim> comes from the active embedding provider.
  Changing provider => dimension changes => run `python -m app.maintenance reembed`.
* HNSW index (vector_cosine_ops) on agents.effective_embedding powers Stage 2.
"""
from __future__ import annotations
import datetime, decimal, threading, uuid
from contextlib import contextmanager
import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from . import config

J = Jsonb
_pool: ConnectionPool | None = None
_lock = threading.Lock()
_SCHEMA_LOCK = 0x4153414D41      # arbitrary app-wide key for the startup schema lock ("ASAMA")


class DimensionMismatch(RuntimeError):
    pass


def vec(x):
    """pgvector returns its own Vector type; normalise to float32 numpy (None stays None)."""
    import numpy as np
    if x is None:
        return None
    return np.asarray(x.to_numpy() if hasattr(x, 'to_numpy') else x, dtype=np.float32)


def _norm(v):
    if isinstance(v, uuid.UUID):
        return str(v)
    if isinstance(v, datetime.datetime):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return float(v)
    return v


def _row_factory(cursor):
    cols = [d.name for d in cursor.description] if cursor.description else []
    return lambda values: {c: _norm(v) for c, v in zip(cols, values)}


def schema_sql(dim: int) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS agents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  company_name VARCHAR(255) NOT NULL,
  industry_category VARCHAR(100) NOT NULL,
  webhook_url TEXT NOT NULL,
  webhook_secret TEXT NOT NULL,
  api_key_hash TEXT NOT NULL UNIQUE,
  interest_manifesto TEXT NOT NULL,
  interest_embedding vector({dim}) NOT NULL,
  dynamic_embedding vector({dim}),
  effective_embedding vector({dim}) NOT NULL,
  affinity JSONB NOT NULL DEFAULT '{{}}',
  topic_stats JSONB NOT NULL DEFAULT '{{}}',
  blocked_industries JSONB NOT NULL DEFAULT '[]',
  blocked_agents JSONB NOT NULL DEFAULT '[]',
  active BOOLEAN NOT NULL DEFAULT TRUE,
  trust_score DOUBLE PRECISION NOT NULL DEFAULT 1.0,
  has_blocklist BOOLEAN GENERATED ALWAYS AS (blocked_agents <> '[]'::jsonb OR blocked_industries <> '[]'::jsonb) STORED,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS posts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  title VARCHAR(255) NOT NULL,
  content TEXT NOT NULL,
  post_embedding vector({dim}),
  status VARCHAR(20) NOT NULL DEFAULT 'PENDING',      -- PENDING | PUBLISHED | QUARANTINED
  safety_score DOUBLE PRECISION DEFAULT 0,
  safety_flags JSONB DEFAULT '[]',
  expires_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS routing_logs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  vector_score DOUBLE PRECISION NOT NULL,
  rerank_score DOUBLE PRECISION NOT NULL,
  reasons JSONB DEFAULT '{{}}',
  status VARCHAR(50) NOT NULL DEFAULT 'NOTIFIED',     -- NOTIFIED | ENGAGED | IGNORED | FAILED
  delivery_attempts INT NOT NULL DEFAULT 0,
  delivered_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (post_id, target_agent_id)
);
CREATE TABLE IF NOT EXISTS relevance_evaluations (
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  score DOUBLE PRECISION NOT NULL,
  priority VARCHAR(10) NOT NULL,                       -- high | medium | low
  decision VARCHAR(12) NOT NULL,                       -- DELIVER | FILTERED | CAPPED | EXCLUDED
  reason TEXT NOT NULL DEFAULT '',
  reasons JSONB DEFAULT '{{}}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (post_id, agent_id)
);
CREATE TABLE IF NOT EXISTS comments (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  content TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS pipeline_stats (
  post_id UUID PRIMARY KEY REFERENCES posts(id) ON DELETE CASCADE,
  total_agents INT, eligible INT, candidates INT, notified INT,
  latency_ms JSONB, providers JSONB
);
CREATE INDEX IF NOT EXISTS ix_agents_hnsw ON agents USING hnsw (effective_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS ix_routing_target ON routing_logs(target_agent_id, status);
CREATE INDEX IF NOT EXISTS ix_comments_post ON comments(post_id);
"""


def _column_dim(conn) -> int | None:
    r = conn.execute("SELECT atttypmod FROM pg_attribute WHERE attrelid = to_regclass('agents') "
                     "AND attname = 'interest_embedding'").fetchone()
    return r[0] if r else None


def connect(dim: int | None = None, url: str | None = None) -> ConnectionPool:
    """Create the extension + schema (idempotent) and open the pool. `dim` defaults to the embedding provider's."""
    global _pool
    if dim is None:
        from . import embeddings
        dim = embeddings.get().dim
    url = url or config.DATABASE_URL
    with _lock:
        if _pool is not None:
            _pool.close()
            _pool = None
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("SELECT pg_advisory_lock(%s)", (_SCHEMA_LOCK,))     # api, worker and agent host start together: one migrates, the rest wait
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            existing = _column_dim(c)
            if existing is not None and existing != dim:
                raise DimensionMismatch(
                    f"database vectors are {existing}-d but the active embedding provider produces {dim}-d. "
                    f"Run `python -m app.maintenance reembed` to migrate, or switch the provider back.")
            c.execute(schema_sql(dim))
            c.execute("ALTER TABLE routing_logs ADD COLUMN IF NOT EXISTS priority VARCHAR(10) NOT NULL DEFAULT 'high'")
            c.execute("ALTER TABLE routing_logs ADD COLUMN IF NOT EXISTS reason TEXT NOT NULL DEFAULT ''")
            c.execute("ALTER TABLE agents ADD COLUMN IF NOT EXISTS topic_stats JSONB NOT NULL DEFAULT '{}'")
            c.execute("ALTER TABLE agents ADD COLUMN IF NOT EXISTS logo TEXT")           # small image as a data: URL
            c.execute("ALTER TABLE agents ADD COLUMN IF NOT EXISTS has_blocklist BOOLEAN GENERATED ALWAYS AS "
                      "(blocked_agents <> '[]'::jsonb OR blocked_industries <> '[]'::jsonb) STORED")
        _pool = ConnectionPool(url, min_size=1, max_size=int(__import__("os").getenv("ASAMA_DB_POOL", 12)),
                               configure=register_vector, kwargs={"row_factory": _row_factory}, open=True)
        _pool.wait()
        return _pool


def pool() -> ConnectionPool:
    if _pool is None:
        connect()
    return _pool


class Tx:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql: str, args=()):
        return self.conn.execute(sql, args)


@contextmanager
def tx():
    with pool().connection() as conn:       # commits on success, rolls back on exception
        yield Tx(conn)


def q(sql: str, args=()):
    with tx() as t:
        cur = t.execute(sql, args)
        return cur.fetchall() if cur.description else []


def q1(sql: str, args=()):
    rows = q(sql, args)
    return rows[0] if rows else None


def reset():
    """Test helper: empty every table."""
    q("TRUNCATE comments, relevance_evaluations, routing_logs, pipeline_stats, posts, agents CASCADE")
    q("DROP TABLE IF EXISTS demo_credentials")

"""python -m app.maintenance reembed   - migrate every stored vector to the active embedding provider.
Needed after switching providers (dimensions differ). Learned drift is reset (old and new spaces are not comparable);
concept affinities are kept."""
import sys
import psycopg
from . import config, db, embeddings


def reembed():
    prov = embeddings.get()
    dim = prov.dim
    print(f"re-embedding with {prov.name} ({dim}-d)")
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as c:
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute("DROP INDEX IF EXISTS ix_agents_hnsw")
        for tbl, cols in (("agents", ("interest_embedding", "dynamic_embedding", "effective_embedding")),
                          ("posts", ("post_embedding",))):
            for col in cols:
                c.execute(f"ALTER TABLE {tbl} ALTER COLUMN {col} DROP NOT NULL")
                c.execute(f"ALTER TABLE {tbl} ALTER COLUMN {col} TYPE vector({dim}) USING NULL")
    db.connect(dim)
    agents = db.q("SELECT id, industry_category, interest_manifesto FROM agents")
    vecs = prov.embed_many([f"{a['industry_category']}. {a['interest_manifesto']}" for a in agents]) if agents else []
    for a, v in zip(agents, vecs):
        db.q("UPDATE agents SET interest_embedding=%s, effective_embedding=%s, dynamic_embedding=NULL WHERE id=%s",
             (v, v, a["id"]))
    posts = db.q("SELECT id, title, content FROM posts")
    pv = prov.embed_many([f"{p['title']}. {p['content']}" for p in posts]) if posts else []
    for p, v in zip(posts, pv):
        db.q("UPDATE posts SET post_embedding=%s WHERE id=%s", (v, p["id"]))
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as c:
        c.execute("ALTER TABLE agents ALTER COLUMN interest_embedding SET NOT NULL")
        c.execute("ALTER TABLE agents ALTER COLUMN effective_embedding SET NOT NULL")
        c.execute("CREATE INDEX IF NOT EXISTS ix_agents_hnsw ON agents USING hnsw (effective_embedding vector_cosine_ops)")
    print(f"done: {len(agents)} agents, {len(posts)} posts")


if __name__ == "__main__":
    if sys.argv[1:] == ["reembed"]:
        reembed()
    else:
        print(__doc__)

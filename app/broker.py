"""Event ingestion with Redis Streams (consumer groups) + an in-process fallback for dev/tests.

  API --XADD--> asama:posts.published --consumer group--> routing workers --XADD--> asama:deliveries
                                                                              --consumer group--> delivery workers
Delivery semantics: at-least-once. A message stays in the group's pending list until the handler returns;
if a worker dies or the handler raises, another worker XAUTOCLAIMs it after STREAM_MIN_IDLE_MS. After
STREAM_MAX_DELIVERIES attempts it is moved to the dead-letter stream. Handlers are idempotent.
"""
from __future__ import annotations
import concurrent.futures as cf, json, logging, threading, time
from . import config

log = logging.getLogger("asama.broker")


class InlineBroker:
    """Same publish() interface, executed in this process. Dev/tests only (no durability, no scale-out).
    autorun=True runs jobs on a thread pool; autorun=False queues them until drain() (deterministic tests)."""
    kind = "inline"

    def __init__(self, autorun: bool = True):
        self.autorun = autorun
        self._pool = cf.ThreadPoolExecutor(max_workers=8, thread_name_prefix="inline-broker")
        self._futures: list[cf.Future] = []
        self._jobs: list[tuple] = []

    def publish(self, stream: str, fields: dict) -> str:
        from . import pipeline
        handler = pipeline.HANDLERS[stream]
        if self.autorun:
            self._futures.append(self._pool.submit(self._run, handler, fields))
        else:
            self._jobs.append((handler, fields))
        return "inline"

    @staticmethod
    def _run(handler, fields):
        try:
            handler(fields)
        except Exception:
            log.exception("inline handler failed")

    def drain(self, timeout: float = 30):
        """Run/wait for every queued job, including jobs enqueued by jobs."""
        deadline = time.time() + timeout
        while (self._jobs or self._futures) and time.time() < deadline:
            if self._jobs:
                handler, fields = self._jobs.pop(0)
                self._run(handler, fields)
            else:
                self._futures.pop(0).result(timeout=max(0.1, deadline - time.time()))


class RedisBroker:
    kind = "redis"

    def __init__(self, url: str):
        import redis
        self.r = redis.Redis.from_url(url, decode_responses=True)
        self.r.ping()

    def publish(self, stream: str, fields: dict) -> str:
        return self.r.xadd(stream, {"data": json.dumps(fields)}, maxlen=200_000, approximate=True)

    def ensure_group(self, stream: str, group: str):
        import redis
        try:
            self.r.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def _process(self, stream, group, msg_id, fields, handler):
        try:
            handler(json.loads(fields["data"]))
        except Exception:
            log.exception("handler failed for %s %s (left pending for retry)", stream, msg_id)
            return False
        self.r.xack(stream, group, msg_id)
        return True

    def _reclaim(self, stream, group, consumer, handler):
        """Take over messages stuck on dead/slow consumers; dead-letter the ones that keep failing."""
        _, msgs, *_ = self.r.xautoclaim(stream, group, consumer, min_idle_time=config.STREAM_MIN_IDLE_MS,
                                        start_id="0-0", count=20)
        for msg_id, fields in msgs:
            info = self.r.xpending_range(stream, group, min=msg_id, max=msg_id, count=1)
            if info and info[0]["times_delivered"] > config.STREAM_MAX_DELIVERIES:
                self.r.xadd(config.STREAM_DLQ, {"stream": stream, "id": msg_id, "data": fields.get("data", "")})
                self.r.xack(stream, group, msg_id)
                log.error("dead-lettered %s %s after %s deliveries", stream, msg_id, info[0]["times_delivered"])
                continue
            self._process(stream, group, msg_id, fields, handler)

    def consume_forever(self, stream: str, consumer: str, handler, stop: threading.Event,
                        group: str | None = None, block_ms: int = 1000):
        group = group or config.CONSUMER_GROUP
        self.ensure_group(stream, group)
        last_reclaim = 0.0
        while not stop.is_set():
            try:
                if time.time() - last_reclaim > min(10.0, config.STREAM_MIN_IDLE_MS / 1000):
                    self._reclaim(stream, group, consumer, handler)
                    last_reclaim = time.time()
                resp = self.r.xreadgroup(group, consumer, {stream: ">"}, count=10, block=block_ms)
                for _, msgs in resp or []:
                    for msg_id, fields in msgs:
                        self._process(stream, group, msg_id, fields, handler)
            except Exception:
                log.exception("consumer loop error; retrying")
                time.sleep(1)


_broker = None
_lock = threading.Lock()


def get():
    global _broker
    with _lock:
        if _broker is None:
            if config.BROKER == "redis":
                _broker = RedisBroker(config.REDIS_URL or "redis://localhost:6379/0")
            else:
                _broker = InlineBroker()
        return _broker


def set_broker(b):
    global _broker
    with _lock:
        _broker = b

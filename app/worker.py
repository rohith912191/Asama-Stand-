"""Stream consumers.  python -m app.worker [--concurrency 4]
Run any number of these processes: Redis consumer groups split the work between them."""
import argparse, logging, os, signal, socket, threading
from . import broker, db, embeddings, pipeline, rerank, safety

log = logging.getLogger("asama.worker")


def start_consumers(concurrency: int, stop: threading.Event) -> list[threading.Thread]:
    b = broker.get()
    if b.kind != "redis":
        raise SystemExit("worker needs ASAMA_REDIS_URL (the inline broker runs jobs inside the API process)")
    threads = []
    for stream, handler in pipeline.HANDLERS.items():
        for i in range(concurrency):
            name = f"{socket.gethostname()}-{os.getpid()}-{stream.split(':')[-1]}-{i}"
            t = threading.Thread(target=b.consume_forever, args=(stream, name, handler, stop),
                                 name=name, daemon=True)
            t.start()
            threads.append(t)
    return threads


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=int(os.getenv("ASAMA_WORKER_CONCURRENCY", 4)))
    n = ap.parse_args().concurrency
    db.connect()                                  # schema + pool
    embeddings.get(); rerank.get(); safety.models()   # load models once, log what is active
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    threads = start_consumers(n, stop)
    log.info("worker up: %d consumers on %s", len(threads), list(pipeline.HANDLERS))
    stop.wait()


if __name__ == "__main__":
    main()

"""Smoke tests for the built package. They need no model or network."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from veracache import SemanticCache

FRANCE = "What is the capital of France?"
PARAPHRASE = "Tell me the capital of France"
GERMANY = "What is the capital of Germany?"


class FakeEmbeddings(BaseHTTPRequestHandler):
    """Calls every prompt similar, so only guards tell them apart."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        data = [
            {"index": index, "embedding": [1.0, len(text) / 300]}
            for index, text in enumerate(texts)
        ]
        payload = json.dumps({"data": data}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def embedder():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeEmbeddings)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    yield {"kind": "remote", "base_url": url, "model": "fake", "dim": 2}
    server.shutdown()


def ask(prompt, **extra):
    return {"tenant": "t", "model": "m", "prompt": prompt, **extra}


def test_get_and_set(embedder):
    async def run():
        cache = await SemanticCache.create(embedder=embedder)
        assert await cache.get(ask(FRANCE)) is None
        await cache.set(ask(FRANCE), "Paris", tags=["geo"], ttl_secs=60)

        exact = await cache.get(ask(FRANCE))
        assert (exact.response, exact.exact, exact.score) == ("Paris", True, 1.0)
        semantic = await cache.get(ask(PARAPHRASE))
        assert (semantic.response, semantic.exact) == ("Paris", False)

        assert await cache.get(ask(GERMANY)) is None
        assert await cache.get(ask(FRANCE, tenant="other")) is None
        messages = [{"role": "user", "content": FRANCE}]
        assert await cache.get({"tenant": "t", "model": "m", "messages": messages})

        report = {"entry_id": exact.entry_id, "correct": False, "score": semantic.score}
        assert await cache.feedback(tenant="t", **report)
        assert not await cache.feedback(tenant="other", **report)
        assert await cache.delete(tag="geo") == 1
        assert await cache.purge_expired() == 0
        assert cache.error_count == 0

    asyncio.run(run())


def test_calls_do_not_block_the_event_loop(embedder):
    async def run():
        cache = await SemanticCache.create(embedder=embedder)
        await cache.set(ask(FRANCE), "Paris")
        hits = await asyncio.gather(*(cache.get(ask(FRANCE)) for _ in range(50)))
        assert all(hit.response == "Paris" for hit in hits)

    asyncio.run(run())


def test_sqlite_survives_a_new_cache(embedder, tmp_path):
    store = {"kind": "sqlite", "path": str(tmp_path / "cache.db")}

    async def run(prompt, answer=None):
        cache = await SemanticCache.create(embedder=embedder, store=store)
        if answer:
            await cache.set(ask(prompt), answer)
        return await cache.get(ask(prompt))

    assert asyncio.run(run(FRANCE, "Paris")).response == "Paris"
    assert asyncio.run(run(FRANCE)).response == "Paris"


def test_mistakes_are_explained(embedder):
    async def run():
        with pytest.raises(ValueError, match="unknown field `treshold`"):
            await SemanticCache.create(treshold=0.9)
        cache = await SemanticCache.create(embedder=embedder)
        with pytest.raises(ValueError, match="missing field `tenant`"):
            await cache.get({"model": "m", "prompt": FRANCE})
        with pytest.raises(ValueError, match="at least one of"):
            await cache.delete()

    asyncio.run(run())


def test_a_broken_embedder_is_a_miss():
    async def run():
        down = {"kind": "remote", "base_url": "http://127.0.0.1:9/v1", "model": "x", "dim": 2}
        cache = await SemanticCache.create(embedder=down)
        assert await cache.get(ask(FRANCE)) is None
        assert cache.error_count == 1

    asyncio.run(run())

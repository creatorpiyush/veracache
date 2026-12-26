import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { SemanticCache } from "veracache";
import { FRANCE, GERMANY, PARAPHRASE, embedder } from "./embeddings.mjs";

const ask = (prompt, extra) => ({ tenant: "t", model: "m", prompt, ...extra });

test("a stored answer serves a paraphrase, but not another question", async () => {
  const cache = await SemanticCache.create({ embedder });
  assert.equal(await cache.get(ask(FRANCE)), null);
  await cache.set(ask(FRANCE), "Paris", { ttl_secs: 60, tags: ["geo"] });

  const exact = await cache.get(ask(FRANCE));
  assert.deepEqual([exact.response, exact.exact, exact.score], ["Paris", true, 1]);
  const semantic = await cache.get(ask(PARAPHRASE));
  assert.deepEqual([semantic.response, semantic.exact], ["Paris", false]);

  assert.equal(await cache.get(ask(GERMANY)), null);
  assert.equal(await cache.get(ask(FRANCE, { tenant: "other" })), null);
  const messages = [{ role: "user", content: FRANCE }];
  assert.ok(await cache.get({ tenant: "t", model: "m", messages, version: undefined }));

  const report = { entry_id: exact.entry_id, correct: false, score: semantic.score };
  assert.equal(await cache.feedback({ tenant: "t", ...report }), true);
  assert.equal(await cache.feedback({ tenant: "other", ...report }), false);
  assert.equal(await cache.delete({ tag: "geo" }), 1);
  assert.equal(await cache.purgeExpired(), 0);
  assert.equal(cache.errorCount, 0);
});

test("mistakes are explained", async () => {
  await assert.rejects(SemanticCache.create({ treshold: 0.9 }), /unknown field `treshold`/);
  const cache = await SemanticCache.create({ embedder });
  await assert.rejects(cache.get({ model: "m", prompt: FRANCE }), /missing field `tenant`/);
  await assert.rejects(cache.set(ask(FRANCE), { text: "Paris" }), /must be a string/);
  await assert.rejects(cache.delete({}), /at least one of/);
  assert.throws(() => new SemanticCache(), /SemanticCache.create/);
});

test("a broken embedder is a miss", async () => {
  const down = { ...embedder, base_url: "http://127.0.0.1:9/v1" };
  const cache = await SemanticCache.create({ embedder: down });
  assert.equal(await cache.get(ask(FRANCE)), null);
  assert.equal(cache.errorCount, 1);
});

test("the SQLite store writes its file", async (t) => {
  const directory = mkdtempSync(join(tmpdir(), "veracache-"));
  t.after(() => {
    try {
      rmSync(directory, { recursive: true, force: true });
    } catch (error) {
      // Windows cannot delete a file that the cache still has open.
      if (process.platform !== "win32") throw error;
    }
  });
  const store = { kind: "sqlite", path: join(directory, "cache.db") };
  const cache = await SemanticCache.create({ embedder, store });
  await cache.set(ask(FRANCE), "Paris");
  assert.equal((await cache.get(ask(FRANCE))).response, "Paris");
});

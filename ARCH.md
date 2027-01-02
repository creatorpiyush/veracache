# Architecture: veracache

Status: built, except for the reranker, which is only a trait.

## 1. Overview

veracache sits between an application and an LLM. For each request it tries to prove that a stored response is a correct answer. If it cannot, the request goes upstream.

```
        Node / Python app      OpenAI SDK client      `veracache eval`
              │                       │                     │
        veracache-node/py       veracache-proxy       veracache-eval
              │                       │                     │
              └───────────┬───────────┴─────────────────────┘
                          ▼
                   veracache (facade)
                          │  composes from config
                          ▼
                   veracache-core ── lookup pipeline, traits, types
                     ▲    ▲    ▲
         ┌───────────┘    │    └───────────┐
   veracache-embed  veracache-store  veracache-guard
```

Two rules shape the design:

- **Wrong answers are worse than misses.** Anything that cannot be verified is rejected.
- **The cache is optional to the caller.** A cache failure becomes a miss, never a failed request.

## 2. Crates and dependency direction

Dependencies point one way, toward `veracache-core`.

| Crate | Owns | Depends on |
|---|---|---|
| `veracache-core` | `Embedder`, `VectorStore`, `Guard`, `Analyzer`, `Reranker` traits; `Analyzed`, `CacheEntry`, `Namespace`; normalization; pipeline | none |
| `veracache-embed` | fastembed and HTTP embedders, LRU | core |
| `veracache-store` | memory, sqlite, redis, pgvector stores; conformance suite | core |
| `veracache-guard` | English analyzer with language check, seven guards | core |
| `veracache` | `Cache` API, config, default composition | core, embed, store, guard |
| `veracache-eval` | Replay, sweep, recommendation, reports | veracache |
| `veracache-proxy` | axum server, SSE tee and replay, admin endpoints | veracache |
| `veracache-cli` | `veracache` binary: `serve`, `eval`, `replay`, `inspect` | proxy, eval |
| `veracache-node`, `veracache-py` | Bindings | veracache |

The pipeline in core knows only traits, so every test can use fakes. Core has no network or ONNX dependency.

## 3. Core contracts

```rust
#[async_trait]
pub trait Embedder: Send + Sync {
    fn id(&self) -> &str;            // part of the namespace
    fn dim(&self) -> usize;
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

#[async_trait]
pub trait VectorStore: Send + Sync {
    async fn upsert(&self, entry: CacheEntry) -> Result<()>;
    async fn search(&self, ns: &Namespace, vector: &[f32], k: usize) -> Result<Vec<Candidate>>;
    async fn get_exact(&self, ns: &Namespace, key_hash: &[u8; 32]) -> Result<Option<CacheEntry>>;
    async fn delete(&self, filter: DeleteFilter) -> Result<u64>;
    async fn record_feedback(&self, tenant_hash: &[u8; 32], id: EntryId, fb: Feedback) -> Result<bool>;
    async fn purge_expired(&self) -> Result<u64>;
}

pub trait Analyzer: Send + Sync {
    fn analyze(&self, text: &str) -> Result<Analyzed>;
}

pub trait Guard: Send + Sync {
    fn name(&self) -> &'static str;
    /// Ok(()) means no objection. Err(reason) rejects this candidate.
    fn check(&self, query: &Analyzed, candidate: &Analyzed) -> Result<(), RejectReason>;
}

#[async_trait]
pub trait Reranker: Send + Sync {
    async fn score(&self, query: &str, candidate: &str) -> Result<f32>;
}
```

`search` takes a required `Namespace`, and no store method can search without one. That makes cross-namespace search unrepresentable at the API.

`Analyzed` holds the prompt text and extracted features: numbers (with their units and the words around them), dates, entities, negations, direction words, and quoted strings. It carries a feature version. Entries analyzed by an older version fail closed, then repopulate as misses.

## 4. Data model

```
CacheEntry {
  id, namespace, tenant_hash, key_hash,
  prompt_text?, analyzed_features?, embedding,
  response, response_meta { model, finish_reason, token counts },
  created_at, ttl, tags[], version,
  evidence [ { level, correct, wrong } ]   // feedback counts by similarity
}
```

In no-text mode `prompt_text` is absent and `analyzed_features` keeps only the feature version and the language result. Guards cannot run without the rest, so that mode is exact-only unless the operator opts into unguarded semantic matching. `response` keeps the original JSON bytes, so a hit returns exactly what upstream sent, and streaming replay derives chunks from it.

## 5. Read path

```
request
  │
  ├─ uncacheable? ──────────────────────────────────► BYPASS, call upstream
  ▼
normalize, build namespace
  │
  ├─ exact lookup (blake3) ── found, not expired ───► HIT
  ▼
analyze ── error ─────────────────────────────────► MISS
  ▼
embed ── error ───────────────────────────────────► MISS
  ▼
ANN top-k within namespace, drop expired
  ▼
threshold filter
  ▼
all guards, on the whole prompts and on each passage that differs
  ▼
embed these passages in one call; the lowest similarity is the score
  ▼
for each candidate, best score first:
  threshold met, and rerank passes if configured? ► HIT
  ▼
none survive ─────────────────────────────────────► MISS
```

Only the exact path skips guards, because the text is identical after normalization. That is why exact hashing preserves case, and uses Unicode NFC: "Turkey" and "turkey" must not collide, and neither must "5²" and "52". Whatever reads a prompt needs the opposite: the embedder and the analyzer get variants such as `ﬁ` and wide letters folded into plain ones (NFKC), because a model takes every wide word for the same unknown word. The analyzer also compares words with characters like `²` or `ˣ` as written, because their plain form means something else.

Guards run in full on the survivors so the trace can report every reject reason. They are synchronous and cheap, since features are precomputed.

A text that both prompts share makes them similar, whatever they ask about it, and it can hold the words that a guard looks for. So in prompts of more than twelve words, `differing_passages` takes out every run of at least eight words that both share, and what is left must pass on its own. Text that only one prompt has, shared text in another place, and passages that are too long or too many are rejections with the reason `passage`. This step is part of the pipeline and not a guard, because it needs the embedder. It can only lower a score or add a rejection. It adds at most one embedding call to a lookup, for all candidates together.

The threshold is the most specific one: learned for the entry, then set for the route, then global. A caller can raise it for one lookup, never lower it. Learning is off by default. When it is on, a miss also returns its near misses, the entries that passed every guard but were not similar enough. The proxy compares their answers with upstream's and records the result as evidence on each entry. See [docs/adaptive-thresholds.md](docs/adaptive-thresholds.md).

## 6. Write path

On a miss, the caller gets the upstream response first. The store happens after, if the response is cacheable: `finish_reason` is `stop`, there is no error, and it is not a tool call unless tool-call caching is enabled.

```
upstream response
  ▼
cacheable? ── no ──► done
  ▼
embed (served by the embedder's LRU)
  ▼
store.upsert(entry) ── error ──► count it, done
```

`get` and `set` are separate calls that share no state, so `set` asks for the embedding again. The embedder's LRU, keyed by normalized text, returns the vector computed during lookup, which keeps the public API simple. Concurrent identical misses may each call upstream and overwrite the same entry, which wastes cost but serves no wrong answer, so it is accepted for v0.1.

## 7. Namespace

```
namespace = blake3(format_version
                   || lp(tenant) || lp(model) || lp(embedder_id)
                   || lp(system_hash) || lp(tools_hash)
                   || lp(response_format) || lp(context_fingerprint)
                   || lp(version_tag))
```

`lp` is a length prefix, which stops adjacent fields from colliding. Tools and response schemas are canonicalized before hashing. `embedder_id` in the namespace means changing models starts a fresh cache instead of comparing incompatible vectors.

## 8. Stores

All backends share one contract and one conformance suite.

| Backend | Entries live | Search | Shared by processes |
|---|---|---|---|
| `memory` | In process, at most `max_entries` | Brute force under ~5k per namespace, HNSW above | No |
| `sqlite` | In a file and in process | `memory`, refilled on start | No, one process locks the file |
| `redis` | Redis 8 or Redis Stack | RediSearch, exact within the namespace | Yes |
| `pgvector` | Postgres | pgvector, exact within the namespace | Yes |

`memory` is the default. The others are feature-gated.

Search cost depends on the size of one namespace, not on other tenants' data. The two servers compare the query with every entry of the namespace, so no result is missed because of a filter. That gets slow in a namespace with more than about 50k entries, where an HNSW index would be needed.

TTL is checked at read time on every backend; background cleanup only reclaims space.

`sqlite` writes the file before memory and deletes from it first, so a deleted entry cannot return after a restart. The database file is readable only by its owner. Table, key, and file formats carry a version and the vector length, so a new format starts empty instead of misreading old data.

## 9. Proxy

```
client ──► axum handler ──► parse ──► Cache::lookup
                                        │
                     HIT ◄──────────────┤
                      │                 └─► MISS ──► reqwest ──► upstream
        stream? replay as SSE : JSON                    │
                                     stream? tee to client + buffer : buffer
                                                        │
                                  clean [DONE], size ok ► Cache::store
```

- **Passthrough**: unknown routes forward unchanged.
- **Isolation by default**: the proxy lists the request fields that never change an answer, such as `user` and `stream`. Every other field, including ones it does not know, goes into the namespace, so an unknown field costs a miss and never a wrong hit.
- **Duplicate keys**: a body that repeats a JSON key is not cached. Upstream might read a different one than the proxy did, and the answer would be stored under the wrong prompt.
- **Two forms, one entry**: streamed and plain requests share entries. An entry stored from a stream without token usage does not serve a caller who expects usage.
- **Client disconnect** on a streaming miss stores nothing and drops the upstream request, so it stops generating.
- **Size limit**: past `max_entry_bytes` the buffer drops and streaming continues.
- **Tenant resolution** runs before cache access, from the configured source. The default is a hash of every credential header the caller sent. A caller with none is not cached. A client's tenant header is trusted only behind a trusted gateway.
- **Feedback** is scoped by `tenant_hash`: an id from another tenant is not found.
- **Lookup deadline**: a lookup slower than `lookup_timeout_ms` is a miss, so a slow store or embedder cannot stall a request. It also leaves the local model's queue. Its answer can still be stored, but only eight such answers at a time, so that a burst does not hold up the lookups after it.
- **Startup validation** rejects unsafe configs instead of warning: multi-tenant mode with no tenant source, or admin endpoints off loopback with no token.
- **Host check**: with no token, requests must name `localhost` or a loopback address as their host, so that a web page cannot reach the proxy through DNS rebinding.

## 10. Bindings

```
index.js / veracache/__init__.py      objects in, objects out, async
        │  JSON text
NativeCache (napi-rs / PyO3)          about one line per method
        │
veracache::JsonCache                  parses, validates, calls Cache
```

Requests, hits, and settings cross the language boundary as JSON text. The parsing lives once, in the facade, where Rust tests cover it, and the settings are the same type the proxy reads. A malformed request raises an error. A cache failure does not: it is a miss.

Node calls run on napi's tokio runtime. Python calls block a worker thread without holding the interpreter lock, and the Python layer runs them through `asyncio.to_thread`.

`veracache/ai` is middleware for the Vercel AI SDK. It follows the proxy's rules: any call option it does not know separates entries, and only complete text answers are stored.

## 11. Eval

`veracache-eval` drives the real `Cache` through a replay with a store and clock it controls, so measured behavior is shipped behavior.

Each sweep point replays the log over a fresh store, because a hit changes what gets stored next. Embeddings are computed once and reused across replays.

```
log ──► embed once ──► replay per threshold ──► decision records ──► correctness ──► report
                                                                         ▲
                                                 labels, then judge, then heuristics
```

Golden similarities, of whole prompts and of their passages, are precomputed per embedder id and committed, so CI needs no model.

`eval/public.py` runs the same code on public questions that no guard was tuned on. It downloads them, so it does not run in CI.

## 12. Observability

Each lookup opens a `tracing` span with its candidates, scores, thresholds, reject reasons, and final decision. The same structured decision record feeds logs, `veracache inspect`, and eval, so there is one definition of what happened.

## 13. Failure behavior

| Failure | Behavior |
|---|---|
| Analyzer error, or feature version unknown | Reject candidate, or miss |
| Embedder down | Miss; upstream serves |
| Store read error | Miss; upstream serves |
| Store write error | Response returned; counted |
| Redis or Postgres does not answer | The call fails after 5 s, so a miss; the proxy stops waiting sooner |
| Upstream error | Passed to the client; not cached |
| Stream cut before `[DONE]` | Not cached |
| Unsafe proxy config | Refuse to start |

## 14. Extension points

| To add | Implement | Registered in |
|---|---|---|
| Embedder | `Embedder` | `veracache-embed`, config |
| Store | `VectorStore`, pass conformance | `veracache-store`, feature flag |
| Guard | `Guard`, add golden pairs | `veracache-guard`, config |
| Language | `Analyzer` | `veracache-guard`, config |
| Reranker | `Reranker` | `veracache`, config |

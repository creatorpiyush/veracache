# Stores

| `cache.store.kind` | Survives a restart | Shared by several proxies | Vector search |
|---|---|---|---|
| `memory` (default) | No | No | HNSW above 5,000 entries per namespace |
| `sqlite` | Yes | No | Same as `memory`, rebuilt at startup |
| `redis` | If Redis persists | Yes | Exact scan of the namespace |
| `pgvector` | Yes | Yes | Exact scan of the namespace |

A namespace is everything that must match before two prompts are even compared: the tenant, model, embedder, system prompt, tools, and every other option that changes the answer.

**`memory`** keeps up to `max_entries`, 100,000 by default, and then drops the oldest.

**`sqlite`** is the same with a file behind it. One process at a time can use the file, which only its owner can read, because it holds prompts and answers.

**`redis`** needs Redis 8 or Redis Stack, because it uses the query engine. Redis Cluster is not supported. Set `maxmemory` with an eviction policy such as `volatile-ttl` to limit its size.

**`pgvector`** creates its table and, if it may, the `vector` extension on first start.

The two shared stores compare a prompt with every entry in its namespace. That finds everything, and gets slow above about 50,000 entries in one namespace.

## Without prompt text

With `store_prompt_text = false` the store holds a hash, an embedding, and the answer, but not the prompt. Guards have nothing to compare then, so only exact matches hit.

An embedding still reveals a lot about its prompt, and answers often repeat the question. This mode limits what is kept. It does not make the data anonymous.

`allow_unguarded_hits = true` brings back semantic matches in this mode, on similarity alone. That is the kind of cache veracache exists to replace.

# veracache

**A semantic cache for LLMs where a hit must be proven safe, not just similar.**

> **Status: early development.** The cache works as a Rust, Node, or Python library and as an OpenAI-compatible proxy, but it is not published and **only understands English: prompts in other languages get exact matches only. Do not use it for real answers yet.**

## The problem

Most semantic caches embed a prompt, find its nearest neighbour, and return the cached answer if cosine similarity passes one global threshold. These prompts are all very similar and need different answers:

| Prompt A | Prompt B | Differs by |
|---|---|---|
| Capital of France? | Capital of Germany? | Entity |
| Revenue in Q2 | Revenue in Q3 | Number |
| Recipe with nuts | Recipe without nuts | Negation |
| Trains from Rome to Milan | Trains from Milan to Rome | Direction |
| Weather today? | Weather tomorrow? | Date |

When a cache gets these wrong, nothing errors. The user just gets the wrong answer.

## The approach

Similarity finds candidates. A guard pipeline decides.

```
request → exact match? → embed → nearest neighbours → threshold
        → guards: number, date, negation, direction, entity, quote, length
        → long prompts: threshold and guards again, for each passage that differs
        → all pass: HIT    any veto: MISS, ask the LLM
```

If a guard finds any reason for doubt, the request is a miss. A miss costs a little money. A false hit costs trust.

The guards do not see everything. Other words can change an answer too, and [questions that other people wrote](#on-questions-that-other-people-wrote) show how often that goes wrong.

## Results

### On difficult pairs

False-hit results on the held-out golden split at threshold 0.88 with bge-small-en-v1.5: 70 pairs, 35 should-hit and 35 should-miss. No guard was tuned on it. It was run after tuning, and again after each later guard fix, with the same results. The `language` and `shared_text` categories were added later. `shared_text` is two questions about the same text.

| Category | False-hit rate, threshold only | False-hit rate, guarded | Hit recall, threshold only | Hit recall, guarded |
|---|---|---|---|---|
| date | 40.0% | 0.0% | 100.0% | 100.0% |
| direction | 50.0% | 0.0% | 100.0% | 100.0% |
| entity | 0.0% | 0.0% | 100.0% | 100.0% |
| follow_up | 60.0% | 0.0% | 66.7% | 66.7% |
| language | 62.5% | n/a, nothing served | 42.9% | 0.0% |
| length | 0.0% | 0.0% | 100.0% | 100.0% |
| negation | 50.0% | 0.0% | 100.0% | 66.7% |
| number | 40.0% | 0.0% | 100.0% | 100.0% |
| quote | 0.0% | 0.0% | 100.0% | 100.0% |
| shared_text | 50.0% | 0.0% | 100.0% | 75.0% |
| **All** | **42.3%** | **0.0%** | **85.7%** | **71.4%** |

Reproduce with `cargo run -p veracache-eval --example guarded held_out 0.88`.

Read these numbers with care. The suite is small and self-authored, so 22 false hits stopped is not a production false-hit rate. At 0.88, similarity alone stops every entity, quote, and length false hit in this split, so it does not exercise those three guards. Run your own logs through `veracache eval` before trusting it.

Prompts that are not English get exact matches only, because the guards only understand English. That is why `language` hit recall is 0%. Of its 7 should-hit pairs, similarity alone served 3, and the language check refuses all 3: a French and a Chinese paraphrase, refused on purpose, and "npm ERR ERESOLVE fix", short English jargon the check cannot recognize. Every other category has the same recall as before the language check.

### On questions that other people wrote

The suite above is difficult on purpose. Ordinary questions mostly differ in ordinary words, and no guard looks at those. There the threshold matters more than the guards. This is veracache on public data that nothing was tuned on:

| Threshold | 0.88, the default | 0.92 | 0.95 |
|---|---|---|---|
| **3,000 pairs from Quora:** hits that people marked as a different question | 22.7% | 16.2% | 10.0% |
| Same questions found | 54.3% | 40.1% | 26.2% |
| **3,000 questions of bank customers:** hits from another topic | 10.6% | 4.3% | 2.0% |
| Served from the cache | 55.9% | 36.8% | 19.7% |
| **3,000 requests to an assistant:** hits from another topic | 5.3% | 2.1% | 1.7% |
| Served from the cache | 30.5% | 18.8% | 9.7% |

On the Quora pairs, similarity alone with a slightly higher threshold does as well as veracache: at 0.90, 21.9% of its hits are marked as a different question, and it finds 56.9% of the same ones.

People marked these questions quickly. Many pairs that they marked as different could share an answer, and two questions about one topic can still need different answers. So use the numbers to compare settings, not as the exact share of wrong answers. To repeat them:

```sh
python3 eval/public.py 0.92
```

### Speed

| | Median | 99th percentile | Command |
|---|---|---|---|
| Exact hit, 100,000 entries | 1.5 µs | 1.8 µs | `cargo bench -p veracache --bench lookup` |
| Semantic hit, 100,000 entries | 67 µs | 125 µs | the same |
| Embedding a short prompt | 7.7 ms | 13 ms | `cargo bench -p veracache --bench embed` |
| What the proxy adds to a miss | 0.5 ms | 1.0 ms | `cargo bench -p veracache-proxy --bench overhead` |

Measured on an Apple M4 Pro that was doing other work too. All but the third use synthetic vectors, so they leave out embedding time. The lookups use four-word prompts, so real prompts will cost more. Prompts of more than twelve words can also need a second embedding call.

## Works today

- **Exact and semantic lookup** in a Rust library, with all seven guards on by default. Guards can be set per route.
- **Decision records**: every lookup reports its candidates, scores, reject reasons, and outcome.
- **Isolation**: a hit never crosses tenant, model, embedder, system prompt, tool schema, or conversation history.
- **Local embedding**: runs bge-small-en-v1.5 in-process, offline once the model is downloaded.
- **Remote embedding**: any OpenAI-compatible `/embeddings` API.
- **Four stores**: in memory, SQLite, Redis, or Postgres with pgvector. All pass one test suite and support TTL and delete by tag, version, or age.
- **Adaptive thresholds**, off by default: each entry gets stricter after a wrong hit, and looser once enough answers have proven right. [How it works](docs/adaptive-thresholds.md).
- **No-text mode**: `store_prompt_text = false` keeps prompts out of the store. Guards need the text, so only exact matches hit in this mode.
- **Fails open**: if the store or embedder fails, the request is a miss, not an error.
- **OpenAI-compatible proxy**: `veracache serve` answers repeats of `/v1/chat/completions` and `/v1/completions` from the cache, streaming included, and passes everything else through.
- **Eval CLI**: `veracache eval` replays your own request log at many thresholds and recommends one for a target false-hit rate, as a table, JSON, or a self-contained HTML page. `veracache replay` and `veracache inspect` show how each request was decided.

- **Node and Python packages** on the same Rust core, with middleware for the Vercel AI SDK. Not on npm or PyPI yet.

## Try it

You need Rust 1.94 or newer and a C++ compiler.

```sh
git clone https://github.com/creatorpiyush/veracache.git
cd veracache
cargo run -p veracache --example paraphrase
```

The first run downloads the embedding model to `.fastembed_cache`. Output:

```
MISS  What is the capital of France?
HIT   What is the capital of France? -> Paris (exact, 1.000)
HIT   What's the capital city of France? -> Paris (semantic, 0.961)
MISS  How do I bake sourdough bread?
```

See [paraphrase.rs](crates/veracache/examples/paraphrase.rs) for the API.

### Run the proxy

```sh
cargo run --release -p veracache-cli -- serve
```

Then point any OpenAI client at `http://127.0.0.1:8080/v1`, with the API key it already uses:

```python
client = OpenAI(base_url="http://127.0.0.1:8080/v1")
```

Every response from a cached endpoint has an `x-veracache` header: `HIT`, `MISS`, or `BYPASS`. A hit also has `x-veracache-score` and `x-veracache-entry-id`. A request is bypassed when a cached answer could be wrong for it: a temperature above 0.3, `n` above 1, a forced tool call, `logprobs`, images, or earlier conversation turns. Two requests share an entry only if they agree on every field that can change the answer, such as `max_tokens` or `seed`.

Requests can carry these headers. None can make matching looser than the config.

| Header | Effect |
|---|---|
| `x-veracache-mode` | `semantic` (default), `exact`, or `off` |
| `x-veracache-threshold` | Raises the similarity threshold |
| `x-veracache-ttl` | Seconds to keep the response, up to the configured limit; 0 does not store it |
| `x-veracache-tags` | Comma-separated tags, for deleting later |

| Endpoint | Purpose |
|---|---|
| `POST /veracache/feedback` | Report whether a hit was right: `{"entry_id": "...", "correct": false, "score": 0.93}` |
| `DELETE /veracache/entries?tag=...` | Delete by `tag`, `version`, or `older_than_secs` |
| `GET /veracache/stats`, `GET /metrics` | Totals as JSON, or for Prometheus |
| `GET /healthz` | Liveness |

Settings are in [veracache.example.toml](veracache.example.toml): `veracache serve --config veracache.toml`, with environment variables on top. By default each API key has its own cache, and so does each organization, project, and cookie used with it. If your upstream identifies callers by a custom header, name it in `tenant.extra_headers`, or callers who share a placeholder key will share a cache. Also, the proxy listens only on loopback. It refuses to start on any other address without an `admin_token`, which feedback and admin requests then send as `x-veracache-token`. The proxy does not check API keys itself: a hit is served to whoever sends the key that stored it.

With Docker, mount a volume so the embedding model is downloaded once:

```sh
docker build -t veracache .
docker run -p 8080:8080 -v veracache:/data -e VERACACHE_ADMIN_TOKEN=change-me veracache
```

### Use it from Node or Python

Build a package from the repository, with Rust installed:

```sh
cd crates/veracache-node && npm install && npm run build    # then npm install <this folder> in your project
uvx maturin build --release -m crates/veracache-py/Cargo.toml --out dist    # then pip install dist/*.whl
```

```js
import { SemanticCache } from "veracache";
const cache = await SemanticCache.create();
const request = { tenant: userId, model, prompt: question };
const hit = await cache.get(request);
if (!hit) await cache.set(request, await askLlm(question));
```

```python
from veracache import SemanticCache
cache = await SemanticCache.create()
request = {"tenant": user_id, "model": model, "prompt": question}
hit = await cache.get(request)
if hit is None:
    await cache.set(request, await ask_llm(question))
```

Settings have the same names as those under `[cache]` in the proxy's config. The [Node](crates/veracache-node/README.md) and [Python](crates/veracache-py/README.md) guides have more, including the AI SDK middleware.

### Choose a store

| `cache.store.kind` | Survives a restart | Shared by several proxies | Vector search |
|---|---|---|---|
| `memory` (default) | No | No | HNSW above 5,000 entries per namespace |
| `sqlite` | Yes | No | Same as `memory`, rebuilt at startup |
| `redis` | If Redis persists | Yes | Exact scan of the namespace |
| `pgvector` | Yes | Yes | Exact scan of the namespace |

`memory` and `sqlite` keep every entry in RAM, up to `max_entries`, and then drop the oldest. `redis` needs Redis 8 or Redis Stack, because it uses the query engine. Redis Cluster is not supported. As a library, each store other than `memory` is behind a feature of the same name.

[compose.yaml](compose.yaml) runs the proxy with Redis:

```sh
VERACACHE_ADMIN_TOKEN=change-me docker compose up --build
```

### Evaluate your own traffic

Write your requests as JSONL, one per line, with the response upstream gave:

```json
{"id": "r1", "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "What is the capital of France?"}], "response": "Paris.", "usage": {"prompt_tokens": 14, "completion_tokens": 3}}
```

`id`, `tenant`, `model`, `tools`, `response_format`, and `usage` are optional. Then:

```sh
cargo run -p veracache-cli -- eval --input log.jsonl --labels labels.jsonl --format html > report.html
```

Each would-be hit is judged by your labels first (`{"a": "r1", "b": "r7", "label": "hit"}`), then by an LLM judge if you pass `--judge openai:<model>`, then by comparing the two logged responses. The report says which was used; the last is only an estimate. Try it on the bundled sample with `--input eval/datasets/sample/log.jsonl --labels eval/datasets/sample/labels.jsonl`, or on the golden suite with `--golden eval/datasets/golden.jsonl`. Run `cargo run -p veracache-cli -- --help` for every option.

### Platforms

| Target | Local embedder | Remote embedder |
|---|---|---|
| Linux x64 and arm64 (gnu) | Yes | Yes |
| macOS arm64 | Yes | Yes |
| Windows x64 | Yes | Yes |
| Linux x64 and arm64 (musl) | No | Yes |
| macOS x64 | No | Yes |

ONNX Runtime has no prebuilt binaries for the last two rows. Build those targets with `--no-default-features` and use the remote embedder.

## Roadmap

| Phase | Delivers | Status |
|---|---|---|
| 0 | Workspace, CI, project skeleton | Done |
| 1 | Core cache: exact and semantic lookup, embedders, memory store | Done |
| 2 | Guard pipeline and golden test suite | Done |
| 3 | Eval CLI | Done |
| 4 | OpenAI-compatible proxy | Done |
| 5 | SQLite, Redis, and pgvector backends | Done |
| 6 | Node and Python packages | Done |
| 7 | Adaptive per-entry thresholds | Done |
| 8 | v0.1 launch: docs, benchmarks, release automation | Ready, not published |

## Documentation

- [User guide](docs/book/src/SUMMARY.md): setup, configuration, stores, guards, evaluation, and limits
- [Examples](examples/README.md): the proxy, Node, and Python
- [Evaluation data](eval/README.md): the golden pairs, and how to add one
- [ARCH.md](ARCH.md): system design
- [Adaptive thresholds](docs/adaptive-thresholds.md): the math, and what it does not guarantee
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute
- [Releasing](docs/releasing.md): how a version is published
- [CHANGELOG.md](CHANGELOG.md)

## License

[MIT](LICENSE)

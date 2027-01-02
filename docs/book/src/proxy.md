# The proxy

The proxy sits between your application and any OpenAI-compatible API.

```sh
veracache serve
```

Point your client at it, with the API key it already uses:

```python
client = OpenAI(base_url="http://127.0.0.1:8080/v1")
```

It answers `/v1/chat/completions` and `/v1/completions` from the cache when that is safe, streaming included. Everything else passes through unchanged.

That includes paths outside `/v1`: a request for `/status` goes to `/status` on the upstream host, even if `base_url` ends in `/v1`. So whoever can reach the proxy can reach every path on that host. If your upstream is an internal server with private paths, block them there or in front of the proxy.

## What happened to my request?

Every response from the two cached endpoints has an `x-veracache` header:

| Value | Meaning |
|---|---|
| `HIT` | Served from the cache, with `x-veracache-score` and `x-veracache-entry-id` |
| `MISS` | Answered upstream, and stored if the answer is complete |
| `BYPASS` | Not looked up, because a cached answer could be wrong |

A request is bypassed if it has a temperature above 0.3, `n` above 1, a forced tool call, `logprobs`, images, or earlier conversation turns. So is one from a caller the proxy cannot identify.

Errors, streams that break off, answers cut short by a length limit, and tool calls are never stored.

## Control one request

None of these headers can make matching looser than your configuration.

| Header | Effect |
|---|---|
| `x-veracache-mode` | `semantic` (default), `exact`, or `off` |
| `x-veracache-threshold` | Raises the similarity threshold |
| `x-veracache-ttl` | Seconds to keep the response, up to the configured limit. 0 does not store it |
| `x-veracache-tags` | Comma-separated tags, for deleting later |

## Who shares a cache?

By default nobody who sends a different API key, organization, project, or cookie. If your upstream identifies callers by another header, name it in `tenant.extra_headers`. Otherwise callers who share a placeholder key share a cache.

The proxy does not check API keys. A hit is served to whoever sends the key that stored it, even if upstream has revoked that key since.

`tenant.mode = "single"` gives everyone one cache. Use it only if every caller may see every answer.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /veracache/feedback` | Reports whether a hit was right: `{"entry_id": "...", "correct": false, "score": 0.93}` |
| `DELETE /veracache/entries?tag=...` | Deletes by `tag`, `version`, or `older_than_secs` |
| `GET /veracache/stats` | Totals as JSON |
| `GET /metrics` | The same for Prometheus |
| `GET /healthz` | Liveness |

The proxy listens only on loopback by default, and refuses any other address without an `admin_token`. Feedback and admin requests then send the token as `x-veracache-token`.

Without a token, the proxy answers only requests whose `Host` is `localhost` or a loopback address, and refuses others with status 403. Otherwise a web page that you open could reach it under the page's own name. Set an `admin_token` if a gateway on the same machine passes on another name.

## Docker

```sh
docker build -t veracache .
docker run -p 8080:8080 -v veracache:/data -e VERACACHE_ADMIN_TOKEN=change-me veracache
```

The volume keeps the embedding model, about 130 MB, between runs. The repository also has a `compose.yaml` that adds Redis.

## What the local model needs

The process takes about 600 MB of memory, and 1.5 GB once the model has read a prompt of 500 words. To measure it on your machine, run `cargo test -p veracache-embed --test memory -- --ignored --nocapture`.

The model reads one prompt after the other, about 100 short ones per second on an Apple M4 Pro. If more arrive, a lookup that waits longer than `lookup_timeout_ms` is a miss, and the request goes upstream as usual. For more traffic, use a remote embedder, or several proxies that share a Redis or Postgres store.

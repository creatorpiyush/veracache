# veracache

A semantic cache for LLMs where a hit must be proven safe, not just similar.

Most semantic caches return the nearest stored answer if it is similar enough, so "capital of France?" can answer "capital of Germany?". veracache uses similarity only to find candidates. Guards then compare numbers, dates, entities, negations, and more, and any doubt is a miss.

> Only English prompts get semantic hits. Prompts in other languages match exactly or not at all.

```js
import { SemanticCache } from "veracache";

const cache = await SemanticCache.create({ store: { kind: "sqlite", path: "cache.db" } });

const request = { tenant: userId, model: "gpt-4o-mini", prompt: question };
const hit = await cache.get(request);
if (!hit) {
  const answer = await askLlm(question);
  await cache.set(request, answer, { ttl_secs: 3600 });
}
```

`tenant` names who may see the answer. Entries are never shared between tenants.

The default embedder runs in your process and downloads its model, about 130 MB, on first use. It is not available for Alpine Linux and Intel Macs. There, and wherever you prefer an API, use any OpenAI-compatible one:

```js
const cache = await SemanticCache.create({
  embedder: {
    kind: "remote",
    base_url: "https://api.openai.com/v1",
    api_key: process.env.OPENAI_API_KEY,
    model: "text-embedding-3-small",
    dim: 1536,
  },
});
```

## Vercel AI SDK

```js
import { wrapLanguageModel, generateText } from "ai";
import { cacheMiddleware } from "veracache/ai";

const model = wrapLanguageModel({
  model: openai("gpt-4o-mini"),
  middleware: cacheMiddleware({ cache, tenant: userId, ttl_secs: 3600 }),
});
const { text, providerMetadata } = await generateText({ model, prompt: question });
// providerMetadata.veracache is set on a hit.
```

It works for `generateText` and `streamText`, needs version 7 of the SDK, and does not cache calls whose answer should be fresh, such as those with a high temperature.

See [the repository](https://github.com/creatorpiyush/veracache) for every setting, the OpenAI-compatible proxy, and how to measure the false-hit rate on your own traffic.

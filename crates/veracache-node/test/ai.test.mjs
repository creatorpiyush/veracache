import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { generateText, streamText, wrapLanguageModel } from "ai";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { SemanticCache } from "veracache";
import { cacheMiddleware } from "veracache/ai";
import { FRANCE, GERMANY, PARAPHRASE, embedder } from "./embeddings.mjs";

const usage = {
  inputTokens: { total: 7, noCache: 7, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 2, text: 2, reasoning: 0 },
};
const stop = { unified: "stop", raw: "stop" };

let calls;
let cache;
beforeEach(async () => {
  calls = 0;
  cache = await SemanticCache.create({ embedder });
});

/** A model that numbers its answers, so a cached one is easy to tell. */
function model({ finishReason = stop, extra = [], tenant = "t", ...options } = {}) {
  const inner = new MockLanguageModelV4({
    doGenerate: async () => ({
      content: [{ type: "text", text: `answer ${++calls}` }, ...extra],
      finishReason,
      usage,
      warnings: [],
      response: { id: "r", modelId: "m", timestamp: new Date() },
    }),
    doStream: async () => ({
      stream: simulateReadableStream({
        chunks: [
          { type: "stream-start", warnings: [] },
          { type: "text-start", id: "1" },
          { type: "text-delta", id: "1", delta: "answer " },
          { type: "text-delta", id: "1", delta: String(++calls) },
          { type: "text-end", id: "1" },
          ...extra,
          { type: "finish", finishReason, usage },
        ],
      }),
    }),
  });
  return wrapLanguageModel({
    model: inner,
    middleware: cacheMiddleware({ cache, tenant, ...options }),
  });
}

const generate = async (model, prompt, extra) =>
  (await generateText({ model, prompt, ...extra })).text;
const stream = async (model, prompt, extra) => {
  let text = "";
  for await (const delta of streamText({ model, prompt, ...extra }).textStream) text += delta;
  return text;
};

test("a hit makes no model call, whichever form stored it", async () => {
  assert.equal(await generate(model(), FRANCE), "answer 1");
  assert.equal(await generate(model(), PARAPHRASE), "answer 1");
  assert.equal(await stream(model(), PARAPHRASE), "answer 1");
  assert.equal(calls, 1);

  assert.equal(await stream(model(), GERMANY), "answer 2");
  assert.equal(await stream(model(), GERMANY), "answer 2");
  assert.equal(await generate(model(), GERMANY), "answer 2");
  assert.equal(calls, 2);
});

test("a hit says so and keeps the usage", async () => {
  await generate(model(), FRANCE);
  const hit = await generateText({ model: model(), prompt: PARAPHRASE });
  assert.match(hit.providerMetadata.veracache.entry_id, /^[0-9a-f]{32}$/);
  assert.equal(hit.usage.inputTokens, 7);
  assert.equal(hit.finishReason, "stop");
});

test("anything else that can change the answer separates entries", async () => {
  await generate(model(), FRANCE);
  for (const extra of [
    { system: "Be brief." },
    { maxOutputTokens: 5 },
    { seed: 1 },
    { providerOptions: { openai: { reasoningEffort: "low" } } },
    { headers: { "X-Org": "a" } },
  ]) {
    const before = calls;
    await generate(model(), FRANCE, extra);
    assert.equal(calls, before + 1, JSON.stringify(extra));
  }
  const before = calls;
  await generate(model({ tenant: "other" }), FRANCE);
  await generate(model({ version: "2" }), FRANCE);
  assert.equal(calls, before + 2);
});

test("calls whose answer must be fresh are not cached", async () => {
  const messages = [
    { role: "user", content: FRANCE },
    { role: "assistant", content: "Paris" },
    { role: "user", content: "And its population?" },
  ];
  const image = [{ role: "user", content: [{ type: "text", text: FRANCE }, { type: "text", text: "x" }] }];
  for (const extra of [{ temperature: 1 }, { messages }, { messages: image }]) {
    const prompt = extra.messages ? undefined : FRANCE;
    await generate(model(), prompt, extra);
    const before = calls;
    await generate(model(), prompt, extra);
    assert.equal(calls, before + 1, JSON.stringify(extra));
  }
});

test("incomplete answers and tool calls are not stored", async () => {
  const cut = { finishReason: { unified: "length", raw: "length" } };
  const tool = {
    extra: [{ type: "tool-call", toolCallId: "1", toolName: "t", input: "{}", providerExecuted: true }],
  };
  for (const options of [cut, tool]) {
    for (const run of [generate, stream]) {
      await run(model(options), FRANCE);
      const before = calls;
      await run(model(options), FRANCE);
      assert.equal(calls, before + 1, `${run.name} ${JSON.stringify(options)}`);
    }
  }
});

test("a stream the caller leaves early is not stored", async () => {
  const wrapped = model();
  const { stream } = await wrapped.doStream({
    prompt: [{ role: "user", content: [{ type: "text", text: FRANCE }] }],
  });
  const reader = stream.getReader();
  await reader.read();
  await reader.cancel();
  assert.equal(await generate(model(), FRANCE), "answer 2");
});

test("a cache failure does not fail the call", async () => {
  cache = { get: () => Promise.reject(new Error("x")), set: () => Promise.reject(new Error("x")) };
  assert.equal(await generate(model(), FRANCE), "answer 1");
  assert.equal(await stream(model(), FRANCE), "answer 2");
});

test("a tenant is required", () => {
  assert.throws(() => cacheMiddleware({ cache }), /tenant must name/);
});

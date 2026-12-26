"use strict";

// Vercel AI SDK middleware. It caches the same requests as the proxy does.

const STORABLE = new Set(["text", "reasoning", "source"]);

function cacheMiddleware({
  cache,
  tenant,
  version,
  route,
  ttl_secs,
  tags,
  max_temperature = 0.3,
}) {
  if (typeof tenant !== "string" || tenant === "") {
    throw new TypeError("tenant must name who may see the cached answers");
  }

  /** The cache request for a call, or null if a cached answer could be wrong. */
  function toRequest(params, model) {
    // Every field not named here goes into the request, even one we do not know.
    const { prompt, tools, toolChoice, abortSignal, includeRawChunks, ...rest } = params;
    const last = prompt.at(-1);
    const part = last?.content[0];
    if (
      rest.temperature > max_temperature ||
      includeRawChunks ||
      !["auto", "none", undefined].includes(toolChoice?.type) ||
      last?.role !== "user" ||
      last.content.length !== 1 ||
      part.type !== "text"
    ) {
      return null;
    }
    const earlier = prompt.slice(0, -1).map((message) =>
      typeof message.content === "string" && message.providerOptions === undefined
        ? { role: message.role, content: message.content }
        : { role: message.role, content: JSON.stringify(message) },
    );
    // The SDK names itself in user-agent for some calls and not for others.
    const headers = Object.entries(rest.headers ?? {})
      .map(([name, value]) => [name.toLowerCase(), value])
      .filter(([name, value]) => name !== "user-agent" && value !== undefined);
    const promptOptions = [last.providerOptions, part.providerOptions];
    return {
      tenant,
      version,
      model: `${model.provider}:${model.modelId}`,
      route: route ?? model.modelId,
      messages: [...earlier, { role: "user", content: part.text }],
      tools,
      response_format: { ...rest, headers: Object.fromEntries(headers), toolChoice, promptOptions },
    };
  }

  /** A cache failure must never fail the call. */
  async function lookup(request) {
    const hit = await cache.get(request).catch(() => null);
    if (!hit) return null;
    const { response, ...veracache } = hit;
    const { providerMetadata, ...answer } = JSON.parse(response);
    return { ...answer, providerMetadata: { ...providerMetadata, veracache } };
  }

  async function store(request, { content, finishReason, usage, providerMetadata }) {
    const answered = content.some((part) => part.type === "text" && part.text.trim() !== "");
    if (finishReason?.unified !== "stop" || !answered) return;
    if (!content.every((part) => STORABLE.has(part.type))) return;
    const response = JSON.stringify({ content, finishReason, usage, providerMetadata });
    await cache.set(request, response, { ttl_secs, tags }).catch(() => {});
  }

  return {
    specificationVersion: "v4",

    async wrapGenerate({ doGenerate, params, model }) {
      const request = toRequest(params, model);
      if (!request) return doGenerate();
      const cached = await lookup(request);
      if (cached) return { ...cached, warnings: [] };
      const result = await doGenerate();
      if (result.structuredOutputText === undefined) await store(request, result);
      return result;
    },

    async wrapStream({ doStream, params, model }) {
      const request = toRequest(params, model);
      if (!request) return doStream();
      const cached = await lookup(request);
      if (cached) return { stream: replay(cached) };

      const { stream, ...result } = await doStream();
      const content = [];
      const open = new Map();
      let finish;
      const recorder = new TransformStream({
        transform(part, controller) {
          controller.enqueue(part);
          const [kind, step] = part.type.split("-");
          if (step === "start" && (kind === "text" || kind === "reasoning")) {
            const block = { type: kind, text: "", providerMetadata: part.providerMetadata };
            open.set(part.id, block);
            content.push(block);
          } else if (step === "delta" && open.has(part.id)) {
            open.get(part.id).text += part.delta;
          } else if (step === "end" && open.has(part.id)) {
            const block = open.get(part.id);
            block.providerMetadata = part.providerMetadata ?? block.providerMetadata;
            if (part.citations) block.citations = part.citations;
          } else if (part.type === "finish") {
            finish = part;
          } else if (!["stream-start", "response-metadata", "ping"].includes(part.type)) {
            // Tool calls, files, and errors end up here and stop it being stored.
            content.push(part);
          }
        },
        // Runs only when the stream ends by itself, not when the caller leaves.
        async flush() {
          if (finish) await store(request, { ...finish, content });
        },
      });
      return { ...result, stream: stream.pipeThrough(recorder) };
    },
  };
}

/** Streams a stored answer. */
function replay({ content, finishReason, usage, providerMetadata }) {
  return new ReadableStream({
    start(controller) {
      controller.enqueue({ type: "stream-start", warnings: [] });
      content.forEach((part, index) => {
        if (part.type === "source") {
          controller.enqueue(part);
          return;
        }
        const id = String(index);
        const { type, text, ...extra } = part;
        controller.enqueue({ type: `${type}-start`, id });
        controller.enqueue({ type: `${type}-delta`, id, delta: text });
        controller.enqueue({ type: `${type}-end`, id, ...extra });
      });
      controller.enqueue({ type: "finish", finishReason, usage, providerMetadata });
      controller.close();
    },
  });
}

module.exports.cacheMiddleware = cacheMiddleware;

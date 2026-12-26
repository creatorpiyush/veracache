// An unmodified OpenAI SDK client pointed at the real `veracache` binary, with
// a mock upstream. Build the binary first: cargo build -p veracache-cli
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:http";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

const BINARY =
  process.env.VERACACHE_BIN ??
  fileURLToPath(new URL("../../target/debug/veracache", import.meta.url));

let upstream, proxy, client;
let calls = 0;

function answer(body, response) {
  calls += 1;
  const text = `The answer is ${calls}.`;
  const base = { id: `id-${calls}`, created: 1, model: body.model };
  const usage = { prompt_tokens: 7, completion_tokens: 4, total_tokens: 11 };
  if (!body.stream) {
    const message = { role: "assistant", content: text, refusal: null };
    const choices = [{ index: 0, message, logprobs: null, finish_reason: "stop" }];
    response.setHeader("content-type", "application/json");
    response.end(JSON.stringify({ ...base, object: "chat.completion", choices, usage }));
    return;
  }
  response.setHeader("content-type", "text/event-stream");
  const send = (delta, finish_reason = null) => {
    const choices = [{ index: 0, delta, logprobs: null, finish_reason }];
    const chunk = { ...base, object: "chat.completion.chunk", choices };
    response.write(`data: ${JSON.stringify(chunk)}\n\n`);
  };
  send({ role: "assistant", content: "" });
  for (const word of text.split(/(?= )/)) send({ content: word });
  send({}, "stop");
  response.end("data: [DONE]\n\n");
}

// Prompts on one topic are close together. Prompts on different topics are not.
function embed(prompt) {
  const topics = ["capital", "bread", "sky"].map((word) => (prompt.includes(word) ? 1 : 0));
  return [...topics, prompt.length / 500];
}

before(async () => {
  upstream = createServer(async (request, response) => {
    let text = "";
    for await (const chunk of request) text += chunk;
    const body = JSON.parse(text);
    if (request.url.endsWith("/embeddings")) {
      const data = body.input.map((input, index) => ({ index, embedding: embed(input) }));
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify({ data }));
    } else {
      answer(body, response);
    }
  });
  upstream.listen(0, "127.0.0.1");
  await once(upstream, "listening");
  const base = `http://127.0.0.1:${upstream.address().port}/v1`;

  proxy = spawn(BINARY, ["serve"], {
    env: {
      ...process.env,
      VERACACHE_LISTEN: "127.0.0.1:0",
      VERACACHE_LOG__FORMAT: "json",
      VERACACHE_UPSTREAM__BASE_URL: base,
      VERACACHE_CACHE__EMBEDDER__KIND: "remote",
      VERACACHE_CACHE__EMBEDDER__BASE_URL: base,
      VERACACHE_CACHE__EMBEDDER__MODEL: "mock",
      VERACACHE_CACHE__EMBEDDER__DIM: "4",
    },
    stdio: ["ignore", "pipe", "inherit"],
  });
  let log = "";
  const address = await new Promise((resolve, reject) => {
    proxy.on("exit", (code) => reject(new Error(`proxy exited with ${code}: ${log}`)));
    proxy.stdout.on("data", (chunk) => {
      log += chunk;
      const line = log.split("\n").find((line) => line.includes('"address"'));
      if (line) resolve(JSON.parse(line).fields.address);
    });
  });
  client = new OpenAI({ apiKey: "sk-test", baseURL: `http://${address}/v1` });
});

after(async () => {
  proxy.kill("SIGTERM");
  const [code] = await once(proxy, "exit");
  upstream.close();
  assert.equal(code, 0, "SIGTERM stops the proxy cleanly");
});

const ask = (content) => ({ model: "gpt-x", messages: [{ role: "user", content }] });

async function plain(content) {
  const { data, response } = await client.chat.completions.create(ask(content)).withResponse();
  return [response.headers.get("x-veracache"), data.choices[0].message.content, data];
}

async function streamed(content) {
  const request = client.chat.completions.create({ ...ask(content), stream: true });
  const { data, response } = await request.withResponse();
  let text = "";
  let finish;
  for await (const chunk of data) {
    text += chunk.choices[0]?.delta?.content ?? "";
    finish = chunk.choices[0]?.finish_reason ?? finish;
  }
  assert.equal(finish, "stop");
  return [response.headers.get("x-veracache"), text];
}

test("a plain request misses, then hits exactly and by meaning", async () => {
  const [first, text, data] = await plain("What is the capital of France?");
  assert.equal(first, "MISS");
  assert.deepEqual(await plain("What is the capital of France?"), ["HIT", text, data]);
  assert.deepEqual(await plain("What's the capital city of France?"), ["HIT", text, data]);
  const [other, otherText] = await plain("What is the capital of Germany?");
  assert.equal(other, "MISS");
  assert.notEqual(otherText, text);
});

test("a streamed request misses, then hits", async () => {
  const [first, text] = await streamed("How do I bake bread at home?");
  assert.equal(first, "MISS");
  assert.deepEqual(await streamed("How do I bake bread at home?"), ["HIT", text]);
});

test("the SDK's stream helper rebuilds the same completion from a hit", async () => {
  const [, text] = await plain("Why is the sky blue at noon?");
  const stream = client.chat.completions.stream(ask("Why is the sky blue at noon?"));
  const completion = await stream.finalChatCompletion();
  assert.equal(completion.choices[0].message.content, text);
});

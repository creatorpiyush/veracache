// Checks a container image the way people run it: two proxies that share one
// Redis, with the real embedding model, in front of a mock upstream.
//
//   docker build --tag veracache . && node scripts/smoke-image.mjs veracache
//
// Set DOCKER=podman to use Podman. Downloads the model (130 MB) every time,
// because a first start has to work.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:http";
import { setTimeout as sleep } from "node:timers/promises";

const image = process.argv[2];
assert.ok(image, "usage: node scripts/smoke-image.mjs <image>");

const docker = (...args) =>
  execFileSync(process.env.DOCKER ?? "docker", args, { encoding: "utf8" }).trim();
// Names the network, the volume, and the start of every container name.
const name = `veracache-smoke-${process.pid}`;
const TOKEN = "smoke";

let calls = 0;
const upstream = createServer(async (request, response) => {
  for await (const _ of request);
  calls += 1;
  const message = { role: "assistant", content: `Answer ${calls}` };
  const body = {
    id: `id-${calls}`,
    object: "chat.completion",
    created: 1,
    model: "m",
    choices: [{ index: 0, message, finish_reason: "stop" }],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
  response.setHeader("content-type", "application/json").end(JSON.stringify(body));
});
// Containers reach the host on an address other than loopback.
upstream.listen(0, "0.0.0.0");
await once(upstream, "listening");

async function until(what, check) {
  for (const end = Date.now() + 120_000; Date.now() < end; await sleep(500)) {
    try {
      if (await check()) return;
    } catch {
      // Not up yet.
    }
  }
  throw new Error(`${what} is not ready after 2 minutes`);
}

function start(proxy) {
  docker(
    ...["run", "--detach", "--name", `${name}-${proxy}`, "--network", name],
    ...["--publish", "127.0.0.1::8080", "--volume", `${name}:/data`],
    ...["--add-host", "upstream:host-gateway"],
    ...["--env", `VERACACHE_ADMIN_TOKEN=${TOKEN}`],
    ...["--env", `VERACACHE_UPSTREAM__BASE_URL=http://upstream:${upstream.address().port}/v1`],
    ...["--env", "VERACACHE_CACHE__STORE__KIND=redis"],
    ...["--env", `VERACACHE_CACHE__STORE__URL=redis://${name}-redis:6379`],
    image,
  );
}

/** The proxy's address, once it answers. A restart can change it. */
async function ready(proxy) {
  const address = docker("port", `${name}-${proxy}`, "8080/tcp").split("\n")[0];
  const base = `http://${address}`;
  await until(`proxy ${proxy}`, async () => (await fetch(`${base}/healthz`)).ok);
  return base;
}

async function ask(base, content, key = "alice") {
  const response = await fetch(`${base}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${key}`,
      "content-type": "application/json",
      "x-veracache-tags": "geo",
    },
    body: JSON.stringify({ model: "m", messages: [{ role: "user", content }] }),
  });
  const body = await response.text();
  assert.equal(response.status, 200, body);
  return [response.headers.get("x-veracache"), JSON.parse(body).choices[0].message.content];
}

const FRANCE = "What is the capital of France?";

try {
  docker("network", "create", name);
  docker("run", "--detach", "--name", `${name}-redis`, "--network", name, "docker.io/library/redis:8");
  await until("Redis", () => docker("exec", `${name}-redis`, "redis-cli", "ping") === "PONG");
  // Both at once, so that they also share the model's first download.
  start("a");
  start("b");
  let [a, b] = await Promise.all([ready("a"), ready("b")]);

  assert.deepEqual(await ask(a, FRANCE), ["MISS", "Answer 1"]);
  assert.deepEqual(await ask(b, FRANCE), ["HIT", "Answer 1"], "proxies share entries");
  assert.deepEqual(await ask(b, "What's the capital city of France?"), ["HIT", "Answer 1"]);
  assert.deepEqual(await ask(b, "What is the capital of Germany?"), ["MISS", "Answer 2"]);
  assert.deepEqual(await ask(b, FRANCE, "bob"), ["MISS", "Answer 3"], "tenants are kept apart");

  docker("restart", `${name}-a`);
  a = await ready("a");
  assert.deepEqual(await ask(a, FRANCE), ["HIT", "Answer 1"], "a restart loses nothing");

  const deleted = await fetch(`${a}/veracache/entries?tag=geo`, {
    method: "DELETE",
    headers: { "x-veracache-token": TOKEN },
  });
  assert.deepEqual(await deleted.json(), { deleted: 3 });
  assert.deepEqual(await ask(b, FRANCE), ["MISS", "Answer 4"], "a delete reaches both proxies");
  console.log(`${image} works`);
} catch (error) {
  for (const proxy of ["a", "b"]) {
    try {
      execFileSync(process.env.DOCKER ?? "docker", ["logs", `${name}-${proxy}`], { stdio: "inherit" });
    } catch {
      // It never started.
    }
  }
  throw error;
} finally {
  upstream.close();
  upstream.closeAllConnections();
  for (const args of [
    ["rm", "--force", "--volumes", `${name}-a`, `${name}-b`, `${name}-redis`],
    ["volume", "rm", "--force", name],
    ["network", "rm", name],
  ]) {
    try {
      docker(...args);
    } catch {
      // Keep the error that led here.
    }
  }
}

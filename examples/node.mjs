// The Node package in your own code. See README.md in this folder for how to
// run it. Once the package is published, import it from "veracache" instead.
import { SemanticCache } from "../crates/veracache-node/index.js";

// Stands in for your call to a model.
async function askLlm(question) {
  return question.includes("France") ? "Paris" : "Berlin";
}

const cache = await SemanticCache.create();

for (const prompt of [
  "What is the capital of France?",
  "What's the capital city of France?",
  "What is the capital of Germany?",
]) {
  // Entries are never shared between tenants, so name who may see the answer.
  const request = { tenant: "user-1", model: "gpt-4o-mini", prompt };
  const hit = await cache.get(request);
  if (hit) {
    console.log(`HIT   ${prompt} -> ${hit.response} (score ${hit.score.toFixed(3)})`);
  } else {
    const answer = await askLlm(prompt);
    await cache.set(request, answer, { ttl_secs: 3600 });
    console.log(`MISS  ${prompt} -> ${answer}`);
  }
}

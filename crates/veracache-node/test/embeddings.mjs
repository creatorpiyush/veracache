// A fake embeddings API that calls every prompt similar, so only guards tell
// them apart. Tests need no model or network.
import { createServer } from "node:http";
import { after } from "node:test";

const server = createServer(async (request, response) => {
  let body = "";
  for await (const chunk of request) body += chunk;
  const data = [JSON.parse(body).input]
    .flat()
    .map((text, index) => ({ index, embedding: [1, text.length / 300] }));
  response.setHeader("content-type", "application/json").end(JSON.stringify({ data }));
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
after(() => server.close());

export const embedder = {
  kind: "remote",
  base_url: `http://127.0.0.1:${server.address().port}/v1`,
  model: "fake",
  dim: 2,
};
export const FRANCE = "What is the capital of France?";
export const PARAPHRASE = "Tell me the capital of France";
export const GERMANY = "What is the capital of Germany?";

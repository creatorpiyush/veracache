# Examples

Run them from the root of the repository. The first run downloads the embedding model, about 130 MB, to `.fastembed_cache`.

| Example | Shows | Needs an API key |
|---|---|---|
| [proxy.py](proxy.py) | An unchanged OpenAI client that talks to the proxy | Yes, or a local model server |
| [node.mjs](node.mjs) | The Node package in your own code | No |
| [python.py](python.py) | The Python package in your own code | No |
| [paraphrase.rs](../crates/veracache/examples/paraphrase.rs) | The Rust library | No |

Each one asks for the capital of France, asks again in other words, and then asks about Germany. The second question is a hit. The third is a miss, because it needs another answer.

## Proxy

Start the proxy in one terminal:

```sh
cargo run --release -p veracache-cli -- serve
```

Then run the client in another one, with your key in `OPENAI_API_KEY`:

```sh
uv run --no-project --with openai examples/proxy.py
```

This sends two short questions to OpenAI, which costs a little. To use a local model server such as Ollama, start the proxy with its address, and name one of its models. The client needs a key, but any text will do:

```sh
VERACACHE_UPSTREAM__BASE_URL=http://localhost:11434/v1 cargo run --release -p veracache-cli -- serve
OPENAI_API_KEY=none MODEL=llama3.2 uv run --no-project --with openai examples/proxy.py
```

## Node

The package is not on npm yet, so build it first:

```sh
(cd crates/veracache-node && npm ci && npm run build)
node examples/node.mjs
```

## Python

The package is not on PyPI yet. This builds it, which takes a few minutes the first time:

```sh
uv run --no-project --with ./crates/veracache-py examples/python.py
```

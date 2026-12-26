# Rust

The `veracache` crate has the whole cache. `veracache-core` alone has the traits and the lookup pipeline, if you want to bring your own embedder, store, or guards.

```rust,no_run,noplayground
{{#include ../../../crates/veracache/examples/paraphrase.rs}}
```

`Settings` builds a cache from the same options the proxy reads:

```rust,ignore
let settings: veracache::Settings = toml::from_str(text)?;
let cache = settings.build().await?;
```

## Features

| Feature | Default | Adds |
|---|---|---|
| `local` | Yes | The in-process embedder, through ONNX Runtime |
| `sqlite`, `redis`, `pgvector` | No | One store each |

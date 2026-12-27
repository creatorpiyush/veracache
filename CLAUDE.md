# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Early development: exact and semantic lookup, guards, the English language check (other languages get exact matches only), decision records, both embedders, all stores (memory, SQLite, Redis, pgvector), the eval CLI (`eval`, `replay`, `inspect`), the proxy (`serve`), and the Node and Python packages, and adaptive thresholds (off by default; the math is in `docs/adaptive-thresholds.md`) work. The docs site (`docs/book`) and the release workflow (`docs/releasing.md`) are ready. Nothing is published yet. The design is in `ARCH.md`.

## What this is

A Rust semantic cache for LLMs where a hit must be proven safe, not just similar. Similarity only finds candidates; a guard pipeline decides. False hits (the user silently gets the wrong answer) are the core bug this project exists to prevent.

## Working rules

- Before adding a new dependency, explain why and ask.
- Check the latest stable crate versions when adding them; don't trust versions from memory.
- Use `#![forbid(unsafe_code)]` in every crate except the bindings crates (`veracache-node`, `veracache-py`).
- Use `#![warn(missing_docs)]` on public crates. Every public item gets a doc comment.
- Put traits at boundaries (embedder, store, guard, analyzer, reranker) so backends are pluggable and testable with fakes.
- Write the failing test first for anything in the guard layer.

## Commands

```sh
cargo test                                   # all tests
cargo test -p veracache-guard                # one crate
cargo test -p veracache-guard <test_name>    # one test
cargo clippy --all-targets -- -D warnings    # lint (must be clean)
cargo fmt --check                            # format check (must pass)
mdbook build docs/book                       # docs site, into target/book
python3 eval/public.py [threshold]           # public questions that no guard is tuned on
cargo build -p veracache-cli && (cd tests/sdk && npm ci && npm test)   # OpenAI SDK against the proxy
cargo test -p veracache-store --features pgvector,redis --lib -- --ignored   # stores that need Docker
(cd crates/veracache-node && npm ci && npm run build && npm test)            # Node package
uvx maturin build -m crates/veracache-py/Cargo.toml --out dist && uv run --isolated --no-project --with dist/*.whl --with pytest pytest crates/veracache-py/tests   # Python package
```

## Architecture

Cargo workspace under `crates/`: `veracache-core` (types, traits, lookup pipeline, config) sits at the center. `-embed`, `-store`, and `-guard` implement its traits. `veracache` is the facade that composes them from config. `-eval`, `-proxy` (axum, OpenAI-compatible, a library), `-cli` (the only binary), `-node` (napi-rs), and `-py` (PyO3) sit on top. Both bindings are thin wrappers over `veracache::JsonCache`; put shared behavior there.

Lookup flow: cacheability check, normalize, build namespace, exact lookup (blake3), analyze, embed, ANN top-k, threshold filter, guards (all must pass), the same two checks for each passage in which long prompts differ, optional rerank, then best surviving candidate is a hit. On a miss, call upstream and store only clean responses. Every decision emits a `tracing` trace, which powers `veracache inspect` and the eval report.

Invariants that span crates:

- **Namespace isolation**: a hit is only possible within one namespace, a hash of tenant, model, embedder id, system prompt, tools schema, response format, context fingerprint, and version tag. Never search across namespaces. The proxy must refuse to start in shared mode without a tenant source.
- **`Analyzed`**: features (numbers, dates, entities, negations, direction words, quotes) are extracted once so guards don't re-parse. Keep it pluggable for language-specific analyzers later.
- **Multi-turn context**: by default only single-user-turn conversations are cached. Never match a context-dependent follow-up against a standalone question.
- **Upstream**: never cache upstream errors. On streaming, store only after a clean `[DONE]`. Redact `Authorization` headers in logs.

`eval/datasets/golden.jsonl` drives the guard tests. The false-hit rate on this suite must not regress.

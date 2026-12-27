# Changelog

Generated from the commit messages by [git-cliff](https://git-cliff.org).

## 0.1.0 (2026-12-27)

### Added

- core: Add core types and traits
- core: Add normalization, namespace builder, and context rules
- store: Add memory store and conformance suite
- core: Add exact and semantic lookup pipeline
- embed: Add local embedder and LRU (#3)
- embed: Add OpenAI-compatible remote embedder (#4)
- store: Add HNSW index for large namespaces (#5)
- Add paraphrase example and lookup benches (#6)
- eval: Add golden suite and threshold-only baseline (#9)
- Add guard pipeline and NumberGuard (#10)
- guard: Add date, negation, and direction guards (#11)
- guard: Add entity, quote, and length guards (#12)
- Add route guards, decision records, and Phase 2 results (#14)
- Give non-English prompts exact matches only (#15)
- Add eval, replay, and inspect commands (#16)
- Add the OpenAI-compatible proxy
- Add SQLite, Redis, and pgvector stores and a no-text mode
- Add Node and Python packages
- Learn a similarity threshold for each entry from feedback
- cli: Print the version with --version

### Fixed

- bench: Make lookup bench pass with guards on (#13)
- proxy: Isolate by query and project, cap TTL, hide passwords
- proxy: Never treat a cookie alone as a caller's identity
- proxy: Stop one crafted request from crashing the process
- guard: Reject to and from the same place
- Never mix up 5² and 52, or x² and x³
- guard: Compare numbers with their units, as in 200mg and 800mg
- guard: Notice numbers that trade places, as in 10 / 2 and 2 / 10
- core: Compare what differs, not the text that two prompts share
- store: Give up on Postgres when it does not answer
- embed: Wait for another process that is downloading the model
- embed: Never empty a file that is named like the lock
- proxy: Name the address or file that stops the start
- embed: Do no work for callers that gave up
- embed: Let the model read at most eight texts at once
- proxy: Keep a burst from holding up the callers after it

### Faster

- store: Copy only the winning entries in a search

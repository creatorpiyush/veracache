# veracache

A semantic cache answers a new question with the stored answer to a similar one. It saves the cost and time of an LLM call.

The risk is a **false hit**: "capital of France?" and "capital of Germany?" are very similar, and need different answers. When a cache confuses them nothing fails. The user just gets a wrong answer.

veracache is built around that risk. Similarity only finds candidates. Seven [guards](guards.md) then look for a reason why the stored answer might be wrong, such as another number, date, or name. Any doubt is a miss, and the LLM answers as usual.

```
request → exact match? → embed → nearest neighbours → threshold
        → guards: number, date, negation, direction, entity, quote, length
        → all pass: HIT    any veto: MISS, ask the LLM
```

You can use it as:

- [an OpenAI-compatible proxy](proxy.md), with no change to your code but the base URL
- a library for [Node](node.md), [Python](python.md), or [Rust](rust.md)

It is early software. Read the [limits](limits.md), and [measure it on your own traffic](eval.md) before you rely on it.

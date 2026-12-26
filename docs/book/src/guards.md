# Guards

Every candidate above the similarity threshold must pass all of them.

| Guard | Rejects when | Example |
|---|---|---|
| `number` | the numbers differ, in digits or words, powers and fractions included | revenue in Q2 / revenue in Q3 |
| `date` | the dates differ, including words like *today* | weather today / weather tomorrow |
| `negation` | only one side is negated | recipe with nuts / recipe without nuts |
| `direction` | directions conflict | trains from Rome to Milan / trains from Milan to Rome |
| `entity` | names conflict | capital of France / capital of Germany |
| `quote` | quoted text or code differs | what does `ls -a` do / what does `ls -l` do |
| `length_ratio` | one prompt is much longer | a question / the same question with ten conditions |

They compare features extracted from the text, not meaning. That makes them fast and predictable, and it means they miss things. See [Limits](limits.md).

The same text always hits. Extra spaces do not count, but case does: "Turkey" and "turkey" are different.

## Only English

The guards know English words. Before any similarity search, a check looks for English in the prompt. If it does not find enough, the prompt can only match exactly. So a German prompt never gets a semantic hit, right or wrong. Very short or technical English can fail the check too, which costs a hit but is safe.

## Turn one off

If a guard is too strict for one model's traffic, turn it off there:

```toml
[cache.routes."gpt-4o-mini"]
disabled_guards = ["length_ratio"]
```

Measure before and after with [`veracache eval`](eval.md).

## Add one

In Rust, implement `Guard` and pass it to `Cache::new` or `Cache::with_route_guards`:

```rust,ignore
impl Guard for CurrencyGuard {
    fn name(&self) -> &'static str {
        "currency"
    }

    fn check(&self, query: &Analyzed, candidate: &Analyzed) -> Result<(), RejectReason> {
        match currency(&query.text) == currency(&candidate.text) {
            true => Ok(()),
            false => Err(RejectReason::new(self.name(), "different currency")),
        }
    }
}
```

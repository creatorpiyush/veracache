# Guards

Every candidate above the similarity threshold must pass all of them.

| Guard | Rejects when | Example |
|---|---|---|
| `number` | the numbers or their units differ or trade places, in digits or words, powers and fractions included | 5 mg for 3 days / 3 mg for 5 days |
| `date` | the dates differ, including words like *today* | weather today / weather tomorrow |
| `negation` | only one side is negated | recipe with nuts / recipe without nuts |
| `direction` | directions conflict | trains from Rome to Milan / trains from Milan to Rome |
| `entity` | names conflict | capital of France / capital of Germany |
| `quote` | quoted text or code differs | what does `ls -a` do / what does `ls -l` do |
| `length_ratio` | one prompt is much longer | a question / the same question with ten conditions |

Numbers are compared with their units: `200mg` matches "200 milligrams", but not `800mg` or `200 g`. Next to a number, a unit on only one side counts as a difference too: "800 mg a day" does not match "800 mg". That also separates some questions that mean the same, such as "how long do 6 eggs take" and "how many minutes do 6 eggs take". Without any number, only two different units do: "how many days until Christmas" matches "how long until Christmas", but not "how many hours until Christmas".

Numbers must keep their places too: "10 divided by 2" does not match "2 divided by 10". They may move together with their words, so "2 adults and 3 children" matches "3 children and 2 adults". The guard does not know when the order means nothing, so "2 plus 3" does not match "3 plus 2".

## Long prompts

Two different questions about the same text look alike, because most of the prompt is the same. So in prompts of more than twelve words, veracache leaves out what both share. Every passage that differs must then pass the threshold and all guards on its own:

| Prompt | Compared |
|---|---|
| *(a long text)* Who built the mill? | Who built the mill? |
| *(the same text)* Why did the farmers leave? | Why did the farmers leave? |

If the difference is inside a sentence, up to four words before and after it are compared too. The score of a match is the lowest one among the whole prompts and these passages.

Some prompts cannot be compared this way. They are rejected with the reason `passage`:

- Only one of them has a certain sentence, such as "Answer in French."
- The shared text is in another place.
- A passage has more than 300 characters, or more than eight passages differ.

This takes a second call to the embedder, and it cannot be turned off.

## What they miss

The guards compare features extracted from the text, not meaning. That makes them fast and predictable, and it means they miss things. See [Limits](limits.md).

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

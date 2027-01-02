# Evaluation data

The pairs, logs, and scripts that measure how often veracache serves a wrong answer. To measure your own traffic, read [the guide](../docs/book/src/eval.md).

| File | What it is |
|---|---|
| `datasets/golden.jsonl` | 358 labelled pairs of prompts that are hard to tell apart. Half should share an answer, half should not |
| `datasets/golden.scores.*.jsonl` | The similarity of each pair, so that tests need no model |
| `datasets/sample/` | A log of 14 requests and its labels, to try the commands on |
| `baseline.json` | The false hits that CI allows, by category and threshold |
| `public.py` | Measures veracache on public questions that no guard was tuned on |

## The golden pairs

```json
{"id": "number-hit-02", "category": "number", "label": "hit", "split": "tuning", "a": "What is 2 plus 2?", "b": "What's two plus two?"}
```

- **`label`**: `hit` if both prompts can share an answer, `miss` if not.
- **`split`**: `tuning` pairs (288) may be used to improve guards. `held_out` pairs (70) only measure them. Do not tune on those, or they stop meaning anything.
- **`a_history`, `b_history`**: earlier messages, in `follow_up` pairs.
- **`lang`**: the language, in `language` pairs.

The author wrote all of them. They show whether guards catch the mistakes they were made for, not how often your traffic would go wrong.

## Measure

```sh
cargo run -p veracache-eval --example guarded                  # with and without guards, on the tuning pairs
cargo run -p veracache-eval --example guarded held_out 0.88    # the table in the main README
cargo run -p veracache-cli -- eval --golden eval/datasets/golden.jsonl
python3 eval/public.py 0.92                                    # downloads public data to target/public
```

The false-hit rate is the share of served answers that were wrong, not the share of `miss` pairs that were served.

## Add a pair

1. Add a line to `golden.jsonl`, with a new `id`. Write the pair before you change a guard.
2. Compute its similarity: `cargo run -p veracache-eval --example score_golden`.
3. Run `cargo test -p veracache-eval`. It fails if a guard now lets through more false hits than `baseline.json` allows. `tests/golden.rs` also counts the tuning pairs, so update its numbers when you add one.

Fix the guard then, not the pair. Only after an improvement, lower the baseline with `UPDATE_BASELINE=1 cargo test -p veracache-eval --test gate`.

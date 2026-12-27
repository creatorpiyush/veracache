# Your semantic cache is lying to you

*Draft. Every number here comes from a command in this repository, given next to it.*

You ask for trains from Rome to Milan. Someone asked for trains from Milan to Rome an hour ago, and the cache has that answer. The two questions have a similarity of 0.998, so you get theirs.

Nothing fails. There is no error, no warning in a log, and the response is fast. It is just wrong.

## The right match scores lower than the wrong one

A semantic cache turns each question into a vector and serves a stored answer when two vectors are similar enough. "Enough" is one number that you choose. Here are three pairs, measured with bge-small-en-v1.5, a small open embedding model:

| Asked before | Asked now | Same answer? | Similarity |
|---|---|---|---|
| What is the capital of France? | What's the capital city of France? | Yes | 0.961 |
| How do I reset my password? | I forgot my password, how can I reset it? | Yes | 0.951 |
| Trains from Rome to Milan | Trains from Milan to Rome | **No** | **0.998** |

No threshold can accept the first two and reject the third.

That is not a flaw in the model. Embeddings measure what a text is about, and the last two questions are about the same thing: trains, Rome, Milan. What differs is one small fact that changes the answer completely.

To see it yourself, write the questions to a file and replay them:

```sh
cat > log.jsonl <<'END'
{"id": "1", "messages": [{"role": "user", "content": "Trains from Rome to Milan"}], "response": "a"}
{"id": "2", "messages": [{"role": "user", "content": "Trains from Milan to Rome"}], "response": "b"}
END
cargo run -p veracache-cli -- inspect --input log.jsonl --id 2
```

## "Just raise the threshold"

This is the usual advice, so I measured it. I wrote 264 pairs of questions: half should share an answer, and half look alike but should not. Then I counted, at each threshold, how many of the served answers were wrong.

| Threshold | Served answers that are wrong | Paraphrases still found |
|---|---|---|
| 0.88 | 42.8% | 93.2% |
| 0.94 | 39.1% | 74.2% |
| 0.98 | **47.1%** | 34.1% |

`cargo run -p veracache-eval --example baseline`

A stricter threshold gives you a cache that rarely hits and is still wrong. At 0.98 it is wrong more often, because people rephrase freely. Real paraphrases fall below the line first. What stays above it are questions that differ by a single word, and that word is often the one that matters.

These pairs are difficult on purpose, so your rate will be lower. How much lower? If you run a semantic cache today, you probably don't know, because a wrong hit looks like any other hit.

## Look for a reason to say no

I built [veracache](https://github.com/creatorpiyush/veracache) around a different rule: similarity may only suggest an answer. Before it is served, seven checks look for a reason why it might be wrong. Do the numbers differ? The dates? The names? Is one question negated? Did "from" and "to" trade places? If any check objects, the question goes to the LLM as if there were no cache.

The checks are plain code, not another model. They take microseconds, and they can tell you why they said no.

I kept 62 more pairs aside, and never tuned the checks on them:

| | Similarity alone | With the checks |
|---|---|---|
| Wrong answers served | 18 of 44 | 0 of 22 |
| Paraphrases found | 83.9% | 71.0% |

`cargo run -p veracache-eval --example guarded held_out 0.88`

So this has a price: some good matches are lost. I think it is the right trade. A missed match costs one LLM call. A wrong answer costs trust, and you don't get to see it happen.

## What it does not solve

Zero out of 22 is a small test that I wrote myself. It does not mean zero for you.

The checks only see what they look for. "Is it safe to eat raw eggs?" and "Is it healthy to eat raw eggs?" have a similarity of 0.954. No number, name, or date differs, so veracache serves one for the other. Two questions about the same long text can look the same too, because the text is most of what gets compared. The checks also only understand English. Questions in other languages get exact matches and nothing else.

## Find your own number

You can do this with any semantic cache, without mine:

1. For every hit, log both questions: the one that was asked, and the one whose answer was served.
2. Read a hundred of them.
3. Count how often the answer was wrong.

If you have a log of requests and answers, `veracache eval` does the replay for you and tells you which threshold, if any, keeps wrong answers below the rate you choose.

Whatever you use, find out the number. Your cache won't tell you.

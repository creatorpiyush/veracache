# Limits

A guard pipeline lowers the risk of a wrong answer. It does not remove it.

**What the guards cannot see.** They compare numbers, dates, names, negations, directions, quotes, and length. Two prompts that differ in anything else and are similar enough will match: "is it safe to eat raw eggs" and "is it healthy to eat raw eggs", for example. Except next to *from*, *to*, *than*, and *vs*, they do not notice names, dates, or other words that trade places: "did Germany beat Brazil" can get the answer to "did Brazil beat Germany". They ignore math and currency signs, so "10 + 2" looks like "10 * 2", -5 °C like 5 °C, and $100 like €100. They do not count *once* and *twice* as numbers. They know the common units only, so two rare ones, such as bar and atmospheres, look alike. A name on only one side does not count as a conflict either. A higher threshold helps. So does [measuring](eval.md).

**Questions that differ in one common word get mixed up.** One test asks 865 different questions that look alike, with the default settings and the local model. Where a guard can tell them apart, such as countries, years, amounts, or routes, none of 488 got a wrong answer. Where one common word makes the difference, 128 of 377 did. "Is it safe to take 800 mg of aspirin?" got the answer about ibuprofen. If your prompts come from a template like that, or if a wrong answer can do harm, use exact matches only. To repeat the test, run `cargo test -p veracache --test crowd -- --ignored --nocapture`.

**The guards refuse good matches too.** The word after *to* counts as a destination, even if it is a verb. So "I want to stop my account" does not match "I want to close my account". The same rule keeps "how to lose weight fast" apart from "how to gain weight fast".

**Long prompts match less often.** Two of them match only if every passage that differs would match [on its own](guards.md#long-prompts). That loses some good matches:

- One prompt has a sentence that the other lacks, even if it is only "Thanks!".
- The questions mean the same only if you know the text, such as "where does the money come from" and "how is the project paid for".
- The same request is written in other words from start to end, so a passage has more than 300 characters.

**A text that is longer than the model reads hides the question.** The search for similar prompts still compares whole prompts, and the local model reads only their first 512 tokens. After a longer text, all questions look the same, and the search returns any five of them. So a reworded question often finds nothing. Put such a text in the system prompt. Then it must match exactly, and only the questions are compared.

**One word is a small difference,** in a long sentence even more so. "Write a short story for children about a fox who finds a key in the forest" can get the answer to the same request "for adults".

**Answers go stale.** The cache does not know that the world changed. Set a TTL that fits your data, and change `version` when your sources change. The proxy keeps answers for at most 24 hours by default.

**Only English** gets semantic hits. See [Guards](guards.md#only-english).

**One turn.** A question with earlier turns is not cached by default, because "and in Germany?" means nothing alone. `prior_turns` lets such questions match when the earlier turns are the same.

**Exact matches skip the guards.** Runs of whitespace count as one space there, so code that differs only in its indentation shares an answer.

**No protection against your own callers.** Within one tenant, a caller can store an answer that others will get, or send false feedback.

**The default threshold is not strict.** The golden suite has a few hundred pairs, written by the author. Zero false hits there does not mean zero in production. On 3,000 pairs of real questions from Quora, people had marked 22.7% of the hits as a different question. At 0.92 it was 16.2%, and at 0.95 it was 10.0%, with less than half of the hits. Try [your own log](eval.md) or [public questions](eval.md#try-it-on-public-questions) before you choose.

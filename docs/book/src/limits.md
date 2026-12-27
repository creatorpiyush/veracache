# Limits

A guard pipeline lowers the risk of a wrong answer. It does not remove it.

**What the guards cannot see.** They compare numbers, dates, names, negations, directions, quotes, and length. Two prompts that differ in anything else and are similar enough will match: "is it safe to eat raw eggs" and "is it healthy to eat raw eggs", for example. Except next to *from*, *to*, *than*, and *vs*, they do not notice names, dates, or other words that trade places: "did Germany beat Brazil" can get the answer to "did Brazil beat Germany". They ignore math and currency signs, so "10 + 2" looks like "10 * 2", -5 °C like 5 °C, and $100 like €100. They do not count *once* and *twice* as numbers. They know the common units only, so two rare ones, such as bar and atmospheres, look alike. A name on only one side does not count as a conflict either. A higher threshold helps. So does [measuring](eval.md).

**A long text hides the question about it.** Two different questions about the same text look alike, because most of the prompt is the same. In our tests, about 50 words of shared text were enough: "who built the mill" got the answer to "why did the farmers stop coming". The local model also reads only the first 512 tokens, so it never sees a question after a longer text. Put such a text in the system prompt. Then it must match exactly, and only the questions are compared.

**Answers go stale.** The cache does not know that the world changed. Set a TTL that fits your data, and change `version` when your sources change. The proxy keeps answers for at most 24 hours by default.

**Only English** gets semantic hits. See [Guards](guards.md#only-english).

**One turn.** A question with earlier turns is not cached by default, because "and in Germany?" means nothing alone. `prior_turns` lets such questions match when the earlier turns are the same.

**Exact matches skip the guards.** Runs of whitespace count as one space there, so code that differs only in its indentation shares an answer.

**No protection against your own callers.** Within one tenant, a caller can store an answer that others will get, or send false feedback.

**The published numbers are small.** The test suite has a few hundred pairs, written by the author. Zero false hits there does not mean zero in production.

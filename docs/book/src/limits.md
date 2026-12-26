# Limits

A guard pipeline lowers the risk of a wrong answer. It does not remove it.

**What the guards cannot see.** They compare numbers, dates, names, negations, directions, quotes, and length. Two prompts that differ in anything else and are similar enough will match: "is it safe to eat raw eggs" and "is it healthy to eat raw eggs", for example. A name on only one side does not count as a conflict either, and neither does `to` against `from`: "flights from Delhi" gets the answer to "flights to Delhi". A higher threshold helps. So does [measuring](eval.md).

**Answers go stale.** The cache does not know that the world changed. Set a TTL that fits your data, and change `version` when your sources change. The proxy keeps answers for at most 24 hours by default.

**Only English** gets semantic hits. See [Guards](guards.md#only-english).

**One turn.** A question with earlier turns is not cached by default, because "and in Germany?" means nothing alone. `prior_turns` lets such questions match when the earlier turns are the same.

**Exact matches skip the guards.** They compare normalized text: runs of whitespace count as one space, and Unicode compatibility forms are unified. Prompts that differ only in those ways share an answer. That includes code that differs only in indentation, and `5²` and `52`.

**No protection against your own callers.** Within one tenant, a caller can store an answer that others will get, or send false feedback.

**The published numbers are small.** The test suite has a few hundred pairs, written by the author. Zero false hits there does not mean zero in production.

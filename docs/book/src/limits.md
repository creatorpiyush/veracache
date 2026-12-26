# Limits

A guard pipeline lowers the risk of a wrong answer. It does not remove it.

**What the guards cannot see.** They compare numbers, dates, names, negations, directions, quotes, and length. Two prompts that differ in anything else and are similar enough will match: "is it safe to eat raw eggs" and "is it healthy to eat raw eggs", for example. Digits joined to letters are not compared: a question about `800mg` can get the answer about `200mg`. Neither is the order of numbers: "10 divided by 2" can get the answer to "2 divided by 10". A name on only one side does not count as a conflict either. A higher threshold helps. So does [measuring](eval.md).

**Answers go stale.** The cache does not know that the world changed. Set a TTL that fits your data, and change `version` when your sources change. The proxy keeps answers for at most 24 hours by default.

**Only English** gets semantic hits. See [Guards](guards.md#only-english).

**One turn.** A question with earlier turns is not cached by default, because "and in Germany?" means nothing alone. `prior_turns` lets such questions match when the earlier turns are the same.

**Exact matches skip the guards.** Runs of whitespace count as one space there, so code that differs only in its indentation shares an answer.

**No protection against your own callers.** Within one tenant, a caller can store an answer that others will get, or send false feedback.

**The published numbers are small.** The test suite has a few hundred pairs, written by the author. Zero false hits there does not mean zero in production.

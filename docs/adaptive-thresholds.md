# Adaptive thresholds

One similarity threshold does not fit every question. With `adaptive` set, each entry gets its own: stricter after a wrong hit, looser once enough answers have proven right. It is off by default.

```toml
[cache.adaptive]
target_error = 0.02   # highest acceptable share of wrong hits
floor = 0.8           # never relax below this similarity
```

Guards still run on every semantic match. A learned threshold replaces the configured one for its entry, and a caller can still ask for a higher one.

## Evidence

Each entry counts reports by similarity, in steps of 0.01:

| Similarity | Correct | Wrong |
|---|---|---|
| 0.92 | 40 | 0 |
| 0.85 | 100 | 1 |

Reports come from two places:

- **Feedback** on a hit. In the proxy that is `POST /veracache/feedback` with the hit's score. Without a score the report counts at 1.00, so it can tighten the entry but never relax it.
- **Near misses.** These are entries that passed every guard and were only not similar enough. The request goes upstream anyway, so the new answer shows whether the stored one would have been right. The proxy counts it as correct only if the text is the same word for word.

Only the counts are stored. The threshold is computed from them at each lookup, so changing `target_error` applies at once.

## Tightening

At or above the configured threshold, a similarity level is blocked while more than `target_error` of its reports are wrong. The entry's threshold becomes the step above the highest blocked level.

Example, with a target of 5% and a configured threshold of 0.88:

- One wrong hit at 0.92, and nothing else: 1 of 1 is wrong. The threshold becomes 0.93.
- 18 correct reports at 0.92 follow: 1 of 19 is 5.3%. Still 0.93.
- One more: 1 of 20 is 5.0%. Back to 0.88.

One complaint is enough, because a wrong hit costs more than a miss.

## Relaxing

Below the configured threshold the burden of proof is reversed. A level opens only when the reports make it very unlikely that its error rate is above the target.

The test compares two explanations of the reports: the error rate is the target `t`, or it is a hopeful `t / 4`. Each report changes how much better the second explains them:

- a correct report multiplies the ratio by `(1 - t/4) / (1 - t)`, slightly above 1
- a wrong report divides it by 4

The level opens when the ratio reaches 20. This is Wald's sequential probability ratio test.

| Target | Correct reports needed, none wrong | More needed for each wrong one |
|---|---|---|
| 1% | 397 | 184 |
| 2% | 198 | 92 |
| 5% | 78 | 36 |
| 10% | 38 | 18 |

**Which reports count.** We assume that errors do not get rarer as similarity falls. Then reports at 0.85 also speak for 0.86 and 0.87, but not for 0.84. For each level we compute the ratio over the reports from that level down to each lower one, as far as the floor, and take the average. Averaging lets a good stretch count even if there are errors far below it, for a few more reports.

**No gaps.** Going down from the configured threshold, the first level that fails the test stops it. Errors at 0.86 block 0.82, however good 0.82 looks.

Example, with a target of 5%, a configured threshold of 0.88, a floor of 0.80, and 100 correct reports at 0.85. Alone they give a ratio of 1.0395^100 = 48.

| Level | Average ratio | Opens? |
|---|---|---|
| 0.87 | 36 | Yes |
| 0.86 | 41 | Yes |
| 0.85 | 48 | Yes |
| 0.84 | 1 | No, nothing was reported there |

The threshold becomes 0.85. A wrong hit at or above 0.88 would override all of this.

## What is guaranteed

Take a level below the configured threshold where an entry's true error rate is above the target. The chance that the cache ever serves the entry at or below that level is at most 1 in 20.

It holds no matter how often we look. Under a true error rate of at least `t`, the ratio does not grow on average, whatever came before. Ville's inequality says such a quantity ever reaches 20 with a chance of at most 1/20. An average of several such ratios behaves the same way. Without this, checking again after each report would open bad levels far more often than 1 in 20: an ordinary confidence interval is only valid for one look. And since no level can be skipped, the highest bad level has to pass the test before anything below it opens, so testing many levels does not add up the risk.

A unit test computes this chance exactly for an entry right at the target, over 1,500 reports, for targets of 1%, 5%, and 20%.

## What is not

- **The assumption can be wrong.** If an entry is wrong more often at 0.87 than at 0.85, and nobody reports at 0.87, reports at 0.85 open both.
- **Reports are trusted.** They only affect the reporting tenant's entries, but within one tenant a wrong report misleads.
- **Missing complaints break the guarantee.** It assumes that wrong answers are reported as often as correct ones. If callers report every correct answer but only some of the wrong ones, bad levels open far more often than 1 in 20. The proxy's near misses avoid this, because it compares the answers itself. Feedback from users does not.
- **The error rate is an average.** It covers all the questions that reach an entry at a level. Many safe rewordings can open a level that also serves a rare question with another answer. Only the guards catch that one.
- **Learning is slow.** An entry needs dozens to hundreds of reports, and they are lost when it expires. Expect gains only for questions that are asked very often, with a long TTL.
- **Another wording counts as wrong.** Long, free-form answers are rarely identical twice, so near misses will not relax those entries. They cannot tighten them either, because only reports at or above the configured threshold do that. An entry that is already blocked can stay blocked longer.
- **A relaxed entry gets no more near misses** at the levels it now serves. From then on only feedback can tighten it.
- **A relaxed level can be slow to close.** One wrong report is enough only at or above the configured threshold. Below it, wrong reports have to outweigh the correct ones: with a target of 5%, a level with 100 correct reports closes after 1 wrong one, and a level with 1,000 after 26.
- **Exact matches are unaffected.** If the stored answer itself is wrong, delete it by tag or let it expire.

## Simulation

Synthetic traffic through the real lookup code, without guards so that errors reach the thresholds: 3,000 requests on 8 topics, where 3 topics have a lookalike with another answer that gets 30% of their requests. Callers report on one hit in five, and equal answers are recognized as equal. The target is 5%. Four runs with different traffic:

| Threshold | Hit rate | Wrong hits | Wrong hits, worst run |
|---|---|---|---|
| fixed 0.95 | 38.4% | 0.0% | 0.2% |
| fixed 0.80 | 99.5% | 6.8% | 11.9% |
| learned from 0.95 | 43.9% | 0.0% | 0.1% |

Reproduce with `cargo test -p veracache --test adaptive -- --nocapture`. It shows that the mechanism works, not what your traffic will gain.

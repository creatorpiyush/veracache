# Evaluate your own traffic

How often would the cache have been wrong on *your* requests? Replay a log to find out. Write one request per line, with the answer upstream gave:

```json
{"id": "r1", "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "What is the capital of France?"}], "response": "Paris.", "usage": {"prompt_tokens": 14, "completion_tokens": 3}}
```

`id`, `tenant`, `model`, `tools`, `response_format`, and `usage` are optional. Then:

```sh
veracache eval --input log.jsonl --format html > report.html
```

It replays the log at many thresholds, judges every would-be hit, and recommends the lowest threshold that keeps the false-hit rate under `--target-fhr`, 1% by default.

## Who judges?

In this order:

1. **Your labels**, with `--labels pairs.jsonl`: `{"a": "r1", "b": "r7", "label": "hit"}`
2. **An LLM**, with `--judge openai:<model>`
3. **A comparison** of the two logged answers, which is only an estimate

The report says how many hits each one judged. Do not trust a recommendation that rests on the third.

## Look at single decisions

```sh
veracache replay --input log.jsonl
veracache inspect --input log.jsonl --id r7
```

`replay` prints one line per request. `inspect` shows every candidate, its score, and why it was rejected.

On a running proxy, set `log.level = "info,veracache::decision=debug"` for the same record of each request.

## Try it on public questions

No log yet? This downloads three public sets of questions into `target/public` and shows how often veracache serves the answer to a different question at the threshold you give. After the first build it takes about a minute.

```sh
python3 eval/public.py 0.92
```

The [README](https://github.com/creatorpiyush/veracache#on-questions-that-other-people-wrote) has the results at three thresholds, and says how to read them.

## Try it on the bundled sample

```sh
veracache eval --input eval/datasets/sample/log.jsonl --labels eval/datasets/sample/labels.jsonl
veracache eval --golden eval/datasets/golden.jsonl
```

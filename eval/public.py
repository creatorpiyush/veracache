"""Checks the cache on questions that other people wrote, and that no guard was
tuned on. After the first build it takes about a minute:

    python3 eval/public.py [threshold]

The data is downloaded into target/public and is not part of this repository.
People marked the questions quickly. Many pairs that they marked as different
could share an answer, and two questions about one topic can still need
different answers. So use the numbers to compare settings, not as the exact
share of wrong answers.
"""

import csv
import json
import random
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "target" / "public"
RELEASE = ROOT / "target" / "release"
BUILD = "cargo build --release -p veracache-cli -p veracache-eval --bins --examples"
SIZE = 3000
SOURCES = {
    # Pairs of questions from Quora, marked as the same question or not.
    "quora.jsonl": "https://huggingface.co/datasets/SetFit/qqp/resolve/"
    "df33eff016c496a5b944d026d5c0b511dc1f64f1/validation.jsonl",
    # BANKING77: questions of bank customers in 77 topics. CC BY 4.0.
    "bank.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv",
    # CLINC150: requests to an assistant in 150 topics. CC BY 3.0.
    "assistant.json": "https://raw.githubusercontent.com/clinc/oos-eval/"
    "828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json",
}


def fetch(name):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCES[name], timeout=60) as response:
            path.write_bytes(response.read())
    return path.open(encoding="utf-8", newline="")


def write(name, rows):
    path = DATA / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def run(program, *arguments):
    command = [RELEASE / program, *map(str, arguments)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{program}: {done.stderr}")
    return done.stdout


def pairs(threshold):
    """Every pair on its own: does the second question get the first one's answer?"""
    rows = [json.loads(line) for line in fetch("quora.jsonl")]
    rows = random.Random(1).sample([r for r in rows if r["text1"] and r["text2"]], SIZE)
    path = write(
        "pairs.jsonl",
        (
            {
                "id": str(i),
                "category": "quora",
                "label": "hit" if row["label"] else "miss",
                "split": "held_out",
                "a": row["text1"],
                "b": row["text2"],
            }
            for i, row in enumerate(rows)
        ),
    )
    run("examples/score_golden", path)
    table = run("examples/guarded", "held_out", threshold, path).splitlines()
    return (
        f"{SIZE} pairs of questions from Quora, {sum(row['label'] for row in rows)} marked as"
        f" the same question. Similarity alone -> veracache:\n{table[-3]}\n{table[-1]}"
    )


def topics(name, questions, threshold):
    """All questions in one cache: is the served answer at least about the same topic?"""
    questions = random.Random(1).sample(questions, SIZE)
    log = write(
        f"{name}.log.jsonl",
        (
            {
                "id": str(i),
                "model": "m",
                "messages": [{"role": "user", "content": text}],
                "response": "x",
            }
            for i, (text, _) in enumerate(questions)
        ),
    )
    rows = json.loads(
        run("veracache", "replay", "--input", log, "--threshold", threshold, "--format", "json")
    )
    served = [(int(r["id"]), int(r["served_from"])) for r in rows if r["served_from"]]
    wrong = sum(questions[a][1] != questions[b][1] for a, b in served)
    return (
        f"{SIZE} {name} questions in one cache, {len({topic for _, topic in questions})} topics:"
        f" {len(served) / SIZE:.1%} served from the cache,"
        f" {wrong / max(len(served), 1):.1%} of these from another topic"
    )


def main():
    threshold = float(sys.argv[1]) if len(sys.argv) > 1 else 0.88
    subprocess.run(BUILD.split(), cwd=ROOT, check=True)
    bank = [(row["text"], row["category"]) for row in csv.DictReader(fetch("bank.csv"))]
    parts = json.load(fetch("assistant.json"))
    assistant = [row for part in ("train", "val", "test") for row in parts[part]]
    with ThreadPoolExecutor() as jobs:
        results = [
            jobs.submit(pairs, threshold),
            jobs.submit(topics, "bank", bank, threshold),
            jobs.submit(topics, "assistant", assistant, threshold),
        ]
        print(f"threshold {threshold}")
        for result in results:
            print(f"\n{result.result()}", flush=True)


if __name__ == "__main__":
    main()

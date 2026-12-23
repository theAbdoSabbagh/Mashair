"""Group by whitespace-normalized sentence before splitting or expanding rows."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from download import CONFIG

LABELS = ["negative", "neutral", "positive"]
TASKS = ["sentence", "aspect"]


def normalize(text):
    return " ".join(text.split())


def read(split):
    groups = defaultdict(list)
    with open(f"data/{split}.csv", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[normalize(row["sentence"])].append(
                (normalize(row["aspect"]), LABELS.index(row["sentiment"])))
    return groups


def expand(groups, keys, task):
    rows = []
    for text in sorted(keys):
        votes = defaultdict(set)
        for aspect, label in groups[text]:
            if task == "sentence":
                aspect = ""
            elif aspect in ("", "NULL") or aspect not in text:
                continue
            votes[aspect].add(label)
        for aspect, labels in votes.items():
            if len(labels) == 1:
                rows.append([text, aspect, next(iter(labels))])
    return rows


def prepare():
    train, test = read("train"), read("test")
    keys = sorted(train.keys() - test.keys())
    print("Excluded train sentences also in test:", len(train) - len(keys))
    random.Random(CONFIG["seed"]).shuffle(keys)
    cut = round(len(keys) * CONFIG["validation_fraction"])
    for task in TASKS:
        for split, source, subset in [("train", train, keys[cut:]),
                                      ("valid", train, keys[:cut]),
                                      ("test", test, test.keys())]:
            rows = expand(source, subset, task)
            print(task, split, len(rows), Counter(r[2] for r in rows))
            Path(f"data/{task}-{split}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    prepare()

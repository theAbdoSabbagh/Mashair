"""Choose settings on validation alone, then measure the complete pipeline."""
import json
from pathlib import Path

from engine import classify_many, combine, components, extractor, load
from evaluate import metrics
from extract import examples, extract
from prepare import LABELS, TASKS


def rows(task, split):
    return json.loads(Path(f"data/{task}-{split}.json").read_text())


def select(task):
    valid = rows(task, "valid")
    gold = [r[2] for r in valid]
    pair = components(task, valid)
    best = -1
    for neutral in (0, .5, -.5, 1, 1.5, 2):
        for weight in (0, 1, .5, .25, .75):
            logits = combine(*pair, weight, neutral)
            score = metrics(gold, logits.argmax(1).tolist())["macro_f1"]
            if score > best:
                settings = dict(weight=weight, neutral=neutral)
                best = score
    return settings, best


def pipeline(policy):
    groups = examples("test")
    tokenizer = load(Path("runs/sentence"))[0]
    terms = extract(extractor(), tokenizer, list(groups))
    pairs = [(t, a, None) for t, group in zip(groups, terms) for a in group[:12]]
    results = classify_many("aspect", pairs, policy)
    gold = {(t, a, LABELS[y]) for t, a, y in rows("aspect", "test")}
    found = {(t, a, r["label"]) for (t, a, _), r in zip(pairs, results)}
    hits = len(gold & found)
    return dict(correct=hits, predicted=len(found), gold=len(gold),
                precision=hits/len(found) if found else 0, recall=hits/len(gold),
                f1=2*hits/(len(found)+len(gold)))


def benchmark():
    policy, report = {}, {}
    for task in TASKS:
        policy[task], validation = select(task)
        report[task] = dict(settings=policy[task], validation_f1=validation)
    Path("runs/policy.json").write_text(json.dumps(policy, indent=2))
    for task in TASKS:
        test = rows(task, "test")
        gold = [r[2] for r in test]
        pair = components(task, test)
        for name, logits in [("joint", pair[1]), ("selected", combine(*pair, **policy[task]))]:
            report[task][name] = metrics(gold, logits.argmax(1).tolist())
    report["end_to_end"] = pipeline(policy)
    Path("reports/workbench.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    benchmark()

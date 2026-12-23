"""Learn explicit aspect terms using WordPiece BIO labels and exact term scoring."""
import json
from pathlib import Path

import torch
from transformers import BertForTokenClassification, BertTokenizerFast, set_seed
from transformers import get_linear_schedule_with_warmup

from model import CONFIG, DEVICE, batches, predict

OUT = Path("runs/extractor")


def examples(split):
    groups = {}
    for task in ("sentence", "aspect"):
        for text, aspect, _ in json.loads(Path(f"data/{task}-{split}.json").read_text()):
            terms = groups.setdefault(text, set())
            if aspect:
                terms.add(aspect)
    return groups


def tokens(tokenizer, texts):
    features = tokenizer(texts, padding="max_length", truncation=True,
                         max_length=CONFIG["max_length"], return_offsets_mapping=True,
                         return_tensors="pt")
    offsets = features.pop("offset_mapping").tolist()
    return features.to(DEVICE), offsets


def tags(text, terms, offsets):
    labels = [0 if end else -100 for start, end in offsets]
    for term in sorted(terms, key=lambda t: (-len(t), t)):
        left = text.index(term)
        span = [i for i, (a, b) in enumerate(offsets) if b > left and a < left + len(term)]
        if span and all(labels[i] == 0 for i in span):
            labels[span[0]] = 1
            for i in span[1:]:
                labels[i] = 2
    return labels


def decode(text, offsets, labels):
    spans = []
    active = False
    for (a, b), label in zip(offsets, labels):
        if not b or not label:
            active = False
            continue
        if label == 1 or not active:
            spans.append([a, b])
        else:
            spans[-1][1] = b
        active = True
    return list(dict.fromkeys(text[a:b] for a, b in spans))


@torch.inference_mode()
def extract(model, tokenizer, texts):
    x, offsets = tokens(tokenizer, texts)
    labels = predict(model, x).argmax(-1).tolist()
    return [decode(*args) for args in zip(texts, offsets, labels)]


def measure(model, tokenizer, groups):
    predictions = extract(model, tokenizer, list(groups))
    hits = sum(len(gold.intersection(p)) for gold, p in zip(groups.values(), predictions))
    total = sum(map(len, groups.values()))
    found = sum(map(len, predictions))
    return dict(sentences=len(groups), gold=total, predicted=found, correct=hits,
                precision=hits/max(found, 1), recall=hits/max(total, 1),
                f1=2*hits/max(total+found, 1))


def train():
    set_seed(CONFIG["seed"])
    tokenizer = BertTokenizerFast.from_pretrained("data/base")
    model = BertForTokenClassification.from_pretrained(
        "data/base", num_labels=3, id2label={0: "O", 1: "B-ASP", 2: "I-ASP"},
        label2id={"O": 0, "B-ASP": 1, "I-ASP": 2}).to(DEVICE)
    groups, valid = examples("train"), examples("valid")
    x, offsets = tokens(tokenizer, list(groups))
    y = torch.tensor([tags(t, groups[t], off) for t, off in zip(groups, offsets)], device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    steps = CONFIG["epochs"] * len(y.split(CONFIG["batch_size"]))
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    best, history = -1, []
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        total = 0
        for idx, batch in batches(x, torch.randperm(len(y), device=DEVICE)):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, labels=y[idx]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            total += float(loss.detach()) * len(idx)
        record = dict(epoch=epoch, loss=total/len(y), **measure(model, tokenizer, valid))
        print(record, flush=True)
        history.append(record)
        if record["f1"] > best:
            best = record["f1"]
            model.save_pretrained(OUT)
            tokenizer.save_pretrained(OUT)
            (OUT / "experiment.json").write_text(json.dumps(dict(
                CONFIG, task="extractor", best_epoch=epoch, smoke=False), indent=2))
    model = BertForTokenClassification.from_pretrained(OUT).to(DEVICE)
    report = dict(validation=history, test=measure(model, tokenizer, examples("test")))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/extraction.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()

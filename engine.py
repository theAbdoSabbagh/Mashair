"""Batch inference for the local review workbench."""
import json
from functools import lru_cache
from pathlib import Path

import torch
from transformers import BertForTokenClassification

from extract import extract
from infer import load
from model import CONFIG, DEVICE, encode, predict
from prepare import LABELS, normalize


@lru_cache(maxsize=1)
def extractor():
    return BertForTokenClassification.from_pretrained(
        "runs/extractor", local_files_only=True).to(DEVICE).eval()


def components(task, rows, weight=None):
    tokenizer, specialist = load(Path("runs") / task)
    x = encode(tokenizer, rows, CONFIG["max_length"])
    original = predict(specialist, x) if weight != 1 else 0
    shared = predict(load(Path("runs/joint"))[1], x) if weight != 0 else 0
    return original, shared


def combine(original, shared, weight, neutral):
    logits = original * (1 - weight) + shared * weight
    logits[:, 1] += neutral
    return logits


def classify_many(task, rows, policy):
    settings = policy[task]
    values = components(task, rows, settings["weight"])
    scores = combine(*values, **settings).softmax(-1).tolist()
    return [dict(label=LABELS[p.index(max(p))], score=round(max(p), 4),
                 scores=dict(zip(LABELS, [round(v, 4) for v in p]))) for p in scores]


def analyze(texts, manual=""):
    texts = [normalize(t) for t in texts]
    if not all(texts):
        raise ValueError("Empty review")
    manual = normalize(manual)
    if manual and any(manual not in t for t in texts):
        raise ValueError("Target missing from review")
    policy = json.loads(Path("runs/policy.json").read_text())
    tokenizer = load(Path("runs/sentence"))[0]
    terms = [[manual] for _ in texts] if manual else extract(extractor(), tokenizer, texts)
    sentences = classify_many("sentence", [(t, "", None) for t in texts], policy)
    pairs = [(t, a, None) for t, group in zip(texts, terms) for a in group[:12]]
    polarities = iter(classify_many("aspect", pairs, policy) if pairs else [])
    output = []
    for text, group, sentence in zip(texts, terms, sentences):
        aspects = [dict(term=a, **next(polarities)) for a in group[:12]]
        length = len(tokenizer.encode(text))
        output.append(dict(text=text, sentence=sentence, aspects=aspects,
                           truncated=length > CONFIG["max_length"] or len(group) > 12,
                           mixed=len({a["label"] for a in aspects}) > 1))
    return output

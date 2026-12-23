"""Shared input representation and model initialization."""
import json
from pathlib import Path

import torch
from transformers import BertForSequenceClassification, BertTokenizerFast, set_seed

from download import CONFIG
from prepare import LABELS, normalize

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    torch.set_num_threads(min(torch.get_num_threads(), 6))


def base():
    set_seed(CONFIG["seed"])
    mapping = dict(enumerate(LABELS))
    model = BertForSequenceClassification.from_pretrained(
        "data/base", id2label=mapping, label2id={v: k for k, v in mapping.items()},
        num_labels=len(LABELS), use_safetensors=True)
    model.config.max_input_length = CONFIG["max_length"]
    return model.to(DEVICE)


def inputs(text, aspect=""):
    text, aspect = normalize(text), normalize(aspect)
    if not text:
        raise ValueError("Enter a non-empty sentence.")
    if not aspect:
        return text
    if aspect not in text:
        raise ValueError("The aspect must occur in the sentence.")
    marked = text.replace(aspect, f' " {aspect} " ', 1)
    return (aspect, marked)


def encode(tokenizer, rows, length):
    batch = tokenizer([inputs(t, a) for t, a, _ in rows], padding="max_length",
                      truncation=True, max_length=length, return_tensors="pt")
    return {k: v.to(DEVICE) for k, v in batch.items()}


def dataset(task, split, limit=None):
    rows = json.loads(Path(f"data/{task}-{split}.json").read_text())[:limit]
    tokenizer = BertTokenizerFast.from_pretrained("data/base")
    return (encode(tokenizer, rows, CONFIG["max_length"]),
            torch.tensor([r[2] for r in rows], device=DEVICE))


def batches(features, indices):
    for idx in indices.split(CONFIG["batch_size"]):
        yield idx, {key: values[idx] for key, values in features.items()}


@torch.inference_mode()
def predict(model, features):
    model.eval()
    indices = torch.arange(len(features["input_ids"]), device=DEVICE)
    return torch.cat([model(**x).logits for _, x in batches(features, indices)])

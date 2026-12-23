"""Run a local checkpoint without downloading anything."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import torch
from transformers import BertForSequenceClassification, BertTokenizerFast

from model import DEVICE, encode
from prepare import normalize


@lru_cache(maxsize=2)
def load(path):
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True).to(DEVICE).eval()
    return tokenizer, model


@torch.inference_mode()
def classify(text, aspect="", root="runs"):
    aspect = normalize(aspect)
    task = "aspect" if aspect else "sentence"
    tokenizer, model = load(Path(root) / task)
    features = encode(tokenizer, [(text, aspect, None)], model.config.max_input_length)
    probs = model(**features).logits[0].softmax(-1)
    label = model.config.id2label[int(probs.argmax())]
    return {"task": task, "label": label, "score": round(float(probs.max()), 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--aspect", default="")
    parser.add_argument("--root", default="runs")
    args = parser.parse_args()
    try:
        print(json.dumps(classify(args.text, args.aspect, args.root)))
    except ValueError as error:
        parser.error(str(error))

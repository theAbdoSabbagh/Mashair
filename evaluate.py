"""Compare held-out predictions with identical label order and test rows."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from transformers import BertForSequenceClassification

from model import CONFIG, DEVICE, base, dataset, inputs, predict
from prepare import LABELS, TASKS


def metrics(y, predictions):
    scores = f1_score(y, predictions, average=None, labels=[0, 1, 2], zero_division=0)
    return dict(accuracy=float(accuracy_score(y, predictions)),
                macro_f1=float(scores.mean()), f1=dict(zip(LABELS, scores.tolist())),
                confusion=confusion_matrix(y, predictions, labels=[0, 1, 2]).tolist())


def texts(rows):
    for text, aspect, _ in rows:
        example = inputs(text, aspect)
        yield " | ".join(example) if aspect else example


def evaluate(task):
    train, test = [json.loads(Path(f"data/{task}-{s}.json").read_text())
                   for s in ("train", "test")]
    x, labels = dataset(task, "test")
    y = labels.cpu().numpy()
    target = [r[2] for r in train]
    linear = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                           min_df=2, sublinear_tf=True),
                           LogisticRegression(C=4, max_iter=500, random_state=CONFIG["seed"]))
    linear.fit(texts(train), target)
    tuned = BertForSequenceClassification.from_pretrained(f"runs/{task}").to(DEVICE)
    predictions = {
        "majority": np.full_like(y, np.bincount(target).argmax()),
        "tfidf": linear.predict(texts(test)),
        "initial": predict(base(), x).argmax(1).cpu().numpy(),
        "tuned": predict(tuned, x).argmax(1).cpu().numpy(),
    }
    result = {name: metrics(y, p) for name, p in predictions.items()}
    if task == "aspect":
        groups = {}
        for text, _, label in test:
            groups.setdefault(text, set()).add(label)
        mixed = np.array([len(groups[text]) > 1 for text, _, _ in test])
        result["mixed"] = {name: metrics(y[mixed], p[mixed]) for name, p in predictions.items()}
    return result


if __name__ == "__main__":
    results = {task: evaluate(task) for task in TASKS}
    Path("reports/metrics.json").write_text(json.dumps(results, indent=2))

"""Fine-tune all parameters and select by validation macro F1."""
import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch.nn.functional import cross_entropy
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

from model import CONFIG, DEVICE, base, batches, dataset, predict
from prepare import TASKS


def train(task, smoke=False):
    root = Path("runs/smoke" if smoke else "runs")
    output = root / task
    output.mkdir(exist_ok=True, parents=True)
    reports = root if smoke else Path("reports")
    reports.mkdir(exist_ok=True)
    model = base()
    x, y = dataset(task, "train", 96 if smoke else None)
    vx, vy = dataset(task, "valid", 48 if smoke else None)
    weights = y.bincount(minlength=3).clamp(min=1).float().rsqrt()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    epochs = 1 if smoke else CONFIG["epochs"]
    steps = epochs * len(y.split(CONFIG["batch_size"]))
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    history, best = [], -1
    print(task, DEVICE, sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=DEVICE)
        for idx, features in batches(x, torch.randperm(len(y), device=DEVICE)):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**features).logits
            loss = cross_entropy(logits, y[idx], weight=weights)
            # Log ordinary CE on both splits so the curves are comparable.
            total += cross_entropy(logits.detach(), y[idx], reduction="sum")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        logits = predict(model, vx)
        score = f1_score(vy.cpu(), logits.argmax(1).cpu(), labels=[0, 1, 2],
                         average="macro", zero_division=0)
        record = dict(epoch=epoch, train_loss=float(total / len(y)),
                      valid_loss=float(cross_entropy(logits, vy)), macro_f1=float(score))
        print(record, flush=True)
        history.append(record)
        (reports / f"{task}.json").write_text(json.dumps(history, indent=2))
        if score > best:
            best = score
            model.save_pretrained(output)
            BertTokenizerFast.from_pretrained("data/base").save_pretrained(output)
            (output / "experiment.json").write_text(json.dumps(
                dict(CONFIG, task=task, best_epoch=epoch, smoke=smoke), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in [args.task] if args.task else TASKS:
        train(name, args.smoke)

"""Stage only known Hugging Face files and notices. Never publish automatically."""
import json
import shutil
from pathlib import Path

from prepare import TASKS


def package(task):
    source = Path("runs") / task
    destination = Path("runs/release") / task
    metadata = json.loads((source / "experiment.json").read_text())
    if metadata["task"] != task or metadata["smoke"]:
        raise ValueError("Expected a full training run for " + task)
    destination.mkdir(parents=True, exist_ok=True)
    files = ["config.json", "model.safetensors", "tokenizer.json", "vocab.txt",
             "special_tokens_map.json", "tokenizer_config.json", "experiment.json"]
    for filename in files:
        shutil.copy(source / filename, destination)
    for filename in ["LICENSE", "ARABIC-BERT-LICENSE", "DATA-LICENSE"]:
        shutil.copy(filename, destination)
    card = Path("MODEL_CARD.md").read_text(encoding="utf-8")
    (destination / "README.md").write_text(
        card.replace("# Mashair", f"# Mashair · {task}", 1), encoding="utf-8")


if __name__ == "__main__":
    for name in TASKS:
        package(name)

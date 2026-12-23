"""Fetch only the pinned CSV, tokenizer and safe weights."""
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

CONFIG = json.loads(Path("config.json").read_text())


def fetch(repo, revision, name, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", name, flush=True)
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    temporary = target.with_suffix(".part")
    with urlopen(url, timeout=120) as response, temporary.open("wb") as out:
        shutil.copyfileobj(response, out)
        size = response.headers.get("Content-Length")
        if size and out.tell() != int(size):
            raise IOError(f"Incomplete download of {name}")
    temporary.replace(target)


if __name__ == "__main__":
    for split in ("train", "test"):
        fetch("datasets/" + CONFIG["dataset"], CONFIG["dataset_revision"],
              f"hotel_review_absa_arabic_{split}.csv", Path(f"data/{split}.csv"))
    for name in ("config.json", "tokenizer_config.json", "special_tokens_map.json",
                 "vocab.txt", "model.safetensors"):
        fetch(CONFIG["base"], CONFIG["base_revision"], name, Path("data/base") / name)

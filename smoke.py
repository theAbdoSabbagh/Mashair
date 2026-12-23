"""Exercise public commands in a fresh directory, leaving full runs untouched."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def smoke():
    with tempfile.TemporaryDirectory() as folder:
        for source in [*Path(".").glob("*.py"), Path("config.json")]:
            shutil.copy(source, folder)

        def run(*args, capture=False):
            return subprocess.run([sys.executable, *args], cwd=folder, check=True,
                                  stdout=subprocess.PIPE if capture else None)

        run("download.py")
        run("prepare.py")
        run("train.py", "--smoke")
        for task, flags in [("sentence", []), ("aspect", ["--aspect", "الخدمة"])]:
            result = run("infer.py", "الخدمة ممتازة", "--root", "runs/smoke",
                         *flags, capture=True)
            data = json.loads(result.stdout)
            if (data["task"] != task or data["label"] not in ("negative", "neutral", "positive")
                    or not 0 <= data["score"] <= 1):
                raise RuntimeError(data)
            print(task, "smoke passed")


if __name__ == "__main__":
    smoke()

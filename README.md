# Mashair · مشاعر

Two small Arabic-BERT classifiers predict **negative, neutral or positive** sentiment for a hotel review sentence or a specific phrase inside it.

## Quick start

Run in the repository root with Python 3.11. The commands use PowerShell and [uv](https://docs.astral.sh/uv/). The CUDA install line matches the tested RTX 3060 setup. Skip that line for the default PyTorch build.

```powershell
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
python download.py
python prepare.py
python train.py
python evaluate.py
python plot.py
python infer.py "الخدمة ممتازة"
python infer.py "الغرفة نظيفة لكن الخدمة سيئة" --aspect "الخدمة"
python -m uvicorn demo:app --host 127.0.0.1 --port 8000
```

Open [the Arabic demo](http://127.0.0.1:8000/) or [the API docs](http://127.0.0.1:8000/docs). Leave the aspect blank for sentence mode. For aspect mode copy an exact phrase from the text. The score is the highest softmax probability and is uncalibrated.

Git excludes datasets and weights. If you have the published checkpoints, put their contents in `runs/sentence/` and `runs/aspect/` and skip directly to inference. Training uses CUDA when available and otherwise CPU. Use `python train.py --task aspect` to retrain one variant. Evaluation expects both.

## Data and scope

The [SemEval 2016 Arabic hotel CSVs](https://huggingface.co/datasets/srinivasbilla/semeval-2016-absa-reviews-arabic) provide Arabic opinion targets, polarities and a predefined test split. This allows both tasks to use the same domain and split boundaries. Star ratings alone would leave the target task unsupervised.

There are 10,509 training and 2,604 test annotations before filtering. We collapse whitespace, group by sentence, remove five overlapping sentences from training and reserve 10% of the remaining training sentences for validation before expanding targets. The CSV lacks review IDs, so related sentences from one review could cross splits.

| Task | Train | Validation | Test | Test negative / neutral / positive |
|---|---:|---:|---:|---:|
| Sentence | 3,671 | 408 | 1,058 | 456 / 39 / 563 |
| Aspect | 8,428 | 898 | 2,314 | 766 / 156 / 1,392 |

* **Sentence** uses one derived label where all opinions agree, including implicit opinions. This selects clearer cases and excludes mixed sentiment. It is a proxy for overall sentiment.
* **Aspect** keeps explicit matching spans, deduplicates sentence–target pairs and drops conflicting labels for the same pair. It predicts polarity given a target. It cannot discover aspects or infer implicit ones.

## Architecture

[Arabic-BERT Mini](https://huggingface.co/asafaya/bert-mini-arabic) offers Arabic pretraining, a compact four-layer encoder with 256 hidden units, and [upstream MIT terms](https://github.com/alisafaya/Arabic-BERT). Each independent checkpoint has 11,549,699 parameters and fits a 6 GB GPU during training here.

```mermaid
flowchart LR
  A[Arabic text] --> B{Target supplied?}
  B -->|No| C[Sentence]
  B -->|Yes| D[Target + sentence with first match quoted]
  C --> E[Sentence BERT Mini]
  D --> F[Aspect BERT Mini]
  E --> G[CLS pooler + dropout + linear]
  F --> H[CLS pooler + dropout + linear]
  G --> I[Three-way softmax]
  H --> I
```

[config.json](config.json) pins source revisions, seed 42, 96 WordPiece tokens, batch size 48 and five epochs. We fine-tune every layer with AdamW, peak learning rate 5e-5, 10% warmup, linear decay, gradient clipping at 1 and inverse square-root class weights. The best validation macro F1 determines each checkpoint. Logs use unweighted cross-entropy for comparable curves. GPU kernels and library builds can affect repeatability.

## Verification

```powershell
python -m unittest -v
python smoke.py
```

The tests check label conflicts and split isolation after preparation. The smoke test downloads fresh inputs to a temporary directory and runs both training and CLI paths on tiny subsets using the installed environment. Smoke scores have no benchmark meaning.

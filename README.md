# Mashair · مشاعر

Two small Arabic-BERT classifiers predict **negative, neutral or positive** sentiment for a hotel review sentence or a specific phrase inside it.

## Local review dashboard

With the environment and both specialist checkpoints installed, run `.\start.ps1` in PowerShell and open [localhost:8000](http://localhost:8000). It reuses an existing server or starts a hidden process on loopback. The demo limits inference to CPU, uses one PyTorch thread and serializes requests. No automatic startup at login. To stop the server, use the server PID shown in `server-error.log` with PowerShell's Stop-Process after verifying the process.

* Try a single review or import up to 12 lines of UTF-8 text. Export sentence and target scores to CSV.
* Blank targets trigger a small hotel dictionary. It can miss spelling variants and unrelated domains. Set an exact target to override suggestions. The overall label can obscure conflicting opinions.
* POST `/analyze` accepts `{"texts":["الغرفة نظيفة لكن الخدمة سيئة"]}` with an optional shared `aspect`. The original `/predict` contract remains available.
* Scores below describe the original classifiers given the correct target. They do not measure automatic suggestions.

### Optional research code

The shared encoder in `train.py --task joint` reached mean validation macro F1 0.678 at epoch 3 ([log](reports/joint.json)). The shared model and BIO extractor are experimental. Their combined test benchmark was interrupted and the extractor checkpoint was damaged. No end-to-end test result is claimed. The default local setup needs neither. On suitable hardware, after the original training steps, run `python train.py --task joint`, then `python extract.py`, then `python benchmark.py` sequentially. These are heavy jobs. The benchmark searches validation logit blends and neutral offsets and writes `runs/policy.json`. When this and the extractor are present, the dashboard uses the neural pipeline. Restart after changing checkpoints.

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

Open [the Arabic demo](http://127.0.0.1:8000/) or [the API docs](http://127.0.0.1:8000/docs). The dashboard always shows sentence sentiment. For aspect mode copy an exact phrase from the text. The score is the highest softmax probability and is uncalibrated.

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

## Demo outputs

These are the responses from the local API on the selected checkpoints. Run `python check_demo.py` to repeat the requests on a temporary local port.

| Text | Target | Label | Score |
|---|---|---|---:|
| الخدمة ممتازة | — | positive | 0.8728 |
| الفندق سيئ جدا | — | negative | 0.9102 |
| الغرفة نظيفة لكن الخدمة سيئة | الغرفة | positive | 0.6639 |
| الغرفة نظيفة لكن الخدمة سيئة | الخدمة | negative | 0.9490 |

## Held-out results

**Aspect macro F1 rose from 0.622 to 0.723 over TF-IDF.** Accuracy fell by 2.25 percentage points. On sentence sentiment, TF-IDF won on both metrics. Macro F1 gives each class equal weight.

| Task | Method | Accuracy | Macro F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---:|---:|---:|---:|---:|
| Sentence | Majority | .532 | .232 | .000 | .000 | .695 |
| Sentence | TF-IDF | .890 | **.649** | .900 | .136 | .911 |
| Sentence | Initial | .162 | .167 | .187 | .085 | .228 |
| Sentence | Tuned | .872 | .608 | .883 | .038 | .903 |
| Aspect | Majority | .602 | .250 | .000 | .000 | .751 |
| Aspect | TF-IDF | .854 | .622 | .856 | .112 | .898 |
| Aspect | Initial | .223 | .171 | .417 | .063 | .034 |
| Aspect | Tuned | .832 | **.723** | .859 | .424 | .886 |

Majority always predicts positive. TF-IDF uses character 2–5 grams with logistic regression on the same training rows, including marked targets for aspect mode. Initial measures the original masked-language encoder with the same seeded random classification head used at training start. It has no trained sentiment head. Both tuned models peaked at epoch 3 on validation macro F1.

On the **467 targets in sentences with multiple distinct test polarities**, tuned aspect macro F1 was .607 versus .475 for TF-IDF. Accuracy was .625 versus .604. These targets are a subset of the full test set. See [raw scores and confusion matrices](reports/metrics.json) in negative, neutral, positive order with true labels in rows.

![Held-out macro F1 by task](reports/comparison.png)
![Training and validation loss](reports/loss.png)

## Limitations

The sentence model recognized only **1 of 39** neutral test sentences. Aspect neutral recall improved over TF-IDF, but the tuned model also mislabeled 201 non-neutral targets as neutral. Prefer the linear baseline for sentence accuracy on this domain. The single-seed results do not establish performance on dialects, sarcasm, social media or other domains. Long inputs can lose context through truncation. Only the first occurrence is marked, including possible substring matches. Avoid decisions about people based on these scores.

## Licence and citation

Mashair code and project contributions use the [MIT licence](LICENSE). Preserve the [Arabic-BERT notice](ARABIC-BERT-LICENSE) and [hotel data notice](DATA-LICENSE). The [original corpus](https://github.com/msmadi/ABSA-Hotels) and pretrained weights remain subject to their source terms. See the [model card](MODEL_CARD.md).

Cite the Git revision used alongside [Safaya et al. (2020)](https://aclanthology.org/2020.semeval-1.271/) and [Pontiki et al. (2016), SemEval Task 5](https://aclanthology.org/S16-1002/).

```bibtex
@software{mashair2026,
  author = {{Mashair contributors}},
  title = {Mashair: Arabic hotel sentiment and aspect polarity with Arabic-BERT Mini},
  year = {2026}
}
```

## Publishing

Run from the activated environment after full training. These PowerShell commands create a public GitHub repository and two model repositories under your accounts. Install GitHub CLI first. The pinned Hugging Face Hub package provides `hf`. Confirm the model card metrics match your run before uploading.

```powershell
gh auth login
gh repo create Mashair --public --source=. --remote=origin --push

hf auth login
$owner = python -c "from huggingface_hub import whoami; print(whoami()['name'])"
python package_models.py
foreach ($task in 'sentence','aspect') {
    $repo = "$owner/mashair-$task"
    hf repo create $repo --repo-type model
    hf upload $repo "runs/release/$task" . --repo-type model
}
```

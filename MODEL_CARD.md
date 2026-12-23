---
language: ar
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: asafaya/bert-mini-arabic
datasets:
- srinivasbilla/semeval-2016-absa-reviews-arabic
metrics:
- accuracy
- f1
---

# Mashair

Arabic hotel sentiment research models. Each release contains one BERT sequence classifier. Check the task in `experiment.json`. The sentence model predicts the polarity of a sentence. The aspect model predicts polarity for an explicit user-provided substring. Neither extracts opinion spans.

## Inputs and use

Load the directory containing this card with Transformers. For aspect inference use both segments in this order. A single plain string omits the conditioning signal.

```python
import json
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast

task = json.load(open("experiment.json"))["task"]
tokenizer = BertTokenizerFast.from_pretrained(".")
model = BertForSequenceClassification.from_pretrained(".").eval()
text = "الغرفة نظيفة لكن الخدمة سيئة" if task == "aspect" else "الخدمة ممتازة"
target = "الخدمة"
args = (target, text.replace(target, f' " {target} " ', 1)) if task == "aspect" else (text,)
batch = tokenizer(*args, max_length=96, truncation=True, return_tensors="pt")
with torch.inference_mode():
    print(model.config.id2label[model(**batch).logits.argmax().item()])
```

Collapse whitespace before matching. Index order is negative, neutral, positive. Scores are uncalibrated. Intended for prototyping and aggregate hotel feedback research with human review.

## Data and training

The [SemEval Arabic hotel mirror](https://huggingface.co/datasets/srinivasbilla/semeval-2016-absa-reviews-arabic) supplies the original train/test division. Remove normalized sentence overlaps from train, then hold out 10% by sentence for validation. Sentence supervision requires unanimous opinions. Aspect supervision requires a matching explicit target with one distinct polarity per sentence–target pair.

Both runs fine-tuned all 11.55M parameters of [Arabic-BERT Mini](https://huggingface.co/asafaya/bert-mini-arabic) for five epochs on an RTX 3060. AdamW used a peak of 5e-5, linear decay after 10% warmup, batch size 48, inverse square-root frequency weighting and seed 42. Validation macro F1 selected epoch 3 for each.

## Evaluation

| Task | Train / validation / test | Accuracy | Macro F1 | TF-IDF macro F1 | Initial macro F1 |
|---|---|---:|---:|---:|---:|
| Sentence | 3671 / 408 / 1058 | .872 | .608 | .649 | .167 |
| Aspect | 8428 / 898 / 2314 | .832 | .723 | .622 | .171 |

Initial uses a randomly initialized classification head. The character TF-IDF logistic regression baseline had higher accuracy on both tasks. On the 467 mixed-polarity targets the aspect checkpoint scored .607 macro F1. Results represent a single run on filtered examples.

## Risks and limits

Sentence labels are derived and omit mixed cases. Sentence neutral F1 is .038 and aspect neutral F1 is .424. Review IDs are unavailable. Related sentences may cross splits. Truncation at 96 tokens and repeated target strings can obscure the relevant opinion. Performance across dialects, demographic groups and other domains is unknown. Avoid automated moderation, individual scoring and high-stakes decisions.

## Attribution

MIT. Retain the project licence and notices for [Arabic-BERT](https://github.com/alisafaya/Arabic-BERT) and [ABSA Hotels](https://github.com/msmadi/ABSA-Hotels). Cite Safaya et al. (2020), Pontiki et al. (2016) and Mashair contributors (2026).

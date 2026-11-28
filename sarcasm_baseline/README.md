# Sarcasm detection on the Conversational Sarcasm Corpus: baseline

Baseline for our sarcasm detection project. A frozen BERT model turns each
response (optionally with its context) into a vector, and a logistic
regression classifier decides whether the response is sarcastic.

## Data

The dataset is `data_full.csv` at the root of this repository: the Conversational Sarcasm Corpus (CSC) from
Jang and Frassinelli (2024), downloaded unchanged from
https://github.com/hyewon-jang-kn/conversational-sarcasm-corpus (MIT license,
license copy in `data/raw/LICENSE`). There are no changes to the dataset since milestone 3.

The raw file has one row per (response, evaluator) pair, so each response
appears 4-6 times. `src/prepare_data.py` collapses this to **7,036 rows, one
per response**, and creates:

| column | meaning |
|---|---|
| `eval_mean`, `eval_sd`, `eval_scores` | mean, spread and list of the 4-6 evaluator ratings |
| `speaker_score` | the writer's own rating |
| `label_perceived` | 1 if `eval_mean >= 3.5` (third-party / perceived sarcasm) |
| `label_intended` | 1 if `speaker_score >= 4` (author / intended sarcasm) |
| `split` | train / val / test |

Rating scale (dataset README and paper): 1 not at all, 2 mostly not,
3 not so much, 4 somewhat, 5 mostly, 6 completely. Following the original
authors, 4-6 counts as sarcastic.

**Split.** 80/10/10, grouped by speaker (no participant appears in two
splits) and stratified on label x relationship (friend/colleague) x context
type (sarcasm-prompting/neutral). See `results/split_summary.csv`.

| split | responses | speakers | % sarcastic (perceived) | % sarcasm-prompting contexts | % best-friend contexts |
|---|---|---|---|---|---|
| train | 5,652 | 151 | 28.6 | 71.9 | 63.6 |
| val | 712 | 19 | 26.3 | 71.9 | 63.5 |
| test | 672 | 18 | 28.0 | 71.4 | 64.3 |

## Models

| name | what it is |
|---|---|
| `majority` | always "not sarcastic" |
| `context_type` | "sarcastic" whenever the scenario was designed to prompt sarcasm (ignores the response) |
| `tfidf_lr` | TF-IDF word uni/bigrams + logistic regression |
| `bert_lr` | frozen `bert-base-uncased`, mean-pooled response vector + logistic regression |
| `bert_ctx_lr` | same, but BERT reads the context and response together (**main baseline**) |

Logistic regression uses balanced class weights; the regularisation strength
`C` is tuned on the validation split (sarcastic-class F1) and the test split is
used once.

## How to run

```bash
pip install -r requirements.txt
bash run_all.sh
```

If the BERT download stalls behind a firewall, set `HF_HUB_DISABLE_XET=1`.
Everything except `embed.py` runs in under a minute.

## Files

```
src/prepare_data.py     aggregate + split
src/embed.py            BERT feature extraction (cached in embeddings/)
src/train_eval.py       all quantitative results
src/error_analysis.py   qualitative analysis -> results/error_analysis.md
src/annotation_check.py our own annotation sanity check (sample + Cohen's kappa)
results/                every table used in the report, plus per-item test predictions
data/annotation/        150-item sample for the team to rate
```

## Headline result (test set, perceived labels)

| model | precision | recall | F1 (sarcastic) | macro F1 | ROC-AUC |
|---|---|---|---|---|---|
| majority | 0.00 | 0.00 | 0.00 | 0.42 | – |
| context_type | 0.35 | 0.90 | 0.51 | 0.51 | – |
| tfidf_lr | 0.48 | 0.71 | 0.57 | 0.67 | 0.76 |
| bert_lr | 0.47 | 0.64 | 0.54 | 0.66 | 0.76 |
| **bert_ctx_lr** | **0.53** | **0.71** | **0.61** | **0.71** | **0.81** |

Full results and discussion are in the milestone report.

## Milestone 5: comparative analysis

Compares the baseline with `distilroberta-base` fine-tuned on situation + response
(`src/finetune.py`), on two test sets: unseen speakers (Milestone 4 split) and
unseen situations (`src/situation_split.py`, 13 held-out scenarios). Also tests
whether errors track emotion (`src/emotion.py`, Hartmann's emotion classifier).

| test setting | model | F1 (sarcastic) | ROC-AUC | within-situation ROC-AUC |
|---|---|---|---|---|
| unseen speakers | baseline | 0.61 | 0.81 | 0.72 |
| unseen speakers | fine-tuned | 0.59 | 0.81 | 0.72 |
| unseen situations | baseline | 0.38 | 0.60 | 0.70 |
| unseen situations | fine-tuned | 0.43 | 0.71 | 0.69 |

Details: `results/comparison.md`, `results/comparison_*.csv`, `results/within_situation.csv`,
`results/emotion_analysis.csv`. Fine-tuned model weights are not saved (only test predictions).


### Annotation check

One team member (Kaasvi) rated a 150-response sample from the unseen-speaker test
set (`data/annotation/annotation_sample.csv`) on the same 1-6 scale as CSC, without
seeing the gold labels. Her ratings are in `data/annotation/scores_kaasvi.csv`. Seven
half-point ratings (3.5 or 4.5) were rounded up to the next whole number.
`python src/annotation_check.py agree` computes Cohen's kappa on the binarised labels
(4 or more = sarcastic):

| comparison | kappa |
|---|---|
| Kaasvi vs CSC evaluators | 0.48 |
| Kaasvi vs CSC speakers | 0.32 |

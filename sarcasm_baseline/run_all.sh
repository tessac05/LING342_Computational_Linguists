#!/usr/bin/env bash
# Reproduce every result in results/ from the raw CSC file.
set -e
cd "$(dirname "$0")"
python src/prepare_data.py      # one row per response + speaker-level split
python src/embed.py             # frozen BERT vectors (slowest step, ~10-15 min on CPU)
python src/train_eval.py        # baselines, test metrics, CV, regression, human reference
python src/error_analysis.py    # qualitative analysis -> results/error_analysis.md

# Milestone 5: comparative analysis
python src/situation_split.py               # scenario-level split (unseen situations)
python src/emotion.py                       # emotion scores for every response
python src/finetune.py --split speaker      # fine-tuned DistilRoBERTa (~25 min on CPU)
python src/finetune.py --split situation    # (~20 min on CPU)
python src/compare.py                       # comparison tables + examples -> results/comparison.md
python src/within_situation.py              # within-situation ROC-AUC
# Milestone 5: our annotation check (needs data/annotation/scores_<name>.csv)
python src/annotation_check.py agree        # Cohen's kappa -> results/our_annotation_agreement.csv
# Milestone 5: our annotation check (needs data/annotation/scores_<name>.csv)
python src/annotation_check.py agree        # Cohen's kappa -> results/our_annotation_agreement.csv

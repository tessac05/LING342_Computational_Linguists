"""Step 1: turn the raw CSC file into one row per response and split it.

The raw file (data/raw/data_full.csv) has one row per (response, evaluator) pair,
so every response appears 4-6 times. We collapse those rows into one row per
response and build two kinds of label:

  * perceived (third-party) sarcasm: the mean of the 4-6 evaluator scores
  * intended (author) sarcasm:       the speaker's own score

Scale (from the dataset README and Jang & Frassinelli 2024):
  1 not at all, 2 mostly not, 3 not so much, 4 somewhat, 5 mostly, 6 completely

Binarisation follows the original paper: 4-6 = sarcastic, 1-3 = not sarcastic.
For the evaluator label we apply that cut-off to the mean score (mean >= 3.5,
i.e. the average evaluator leaned towards "somewhat" or higher).

Split: 80/10/10 train/val/test, grouped by speaker so that no participant's
responses appear in more than one split, and stratified on perceived label x
relationship (friend/colleague) x context type (sarcasm-prompting/neutral) so
those mixes are similar in every split.

Usage:  python src/prepare_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "data_full.csv"
if not RAW.exists():  # in the team repo the dataset sits at the repo root
    RAW = ROOT.parent / "data_full.csv"
OUT = ROOT / "data" / "processed"
SEED = 42
THRESHOLD = 3.5  # on the 1-6 scale: >= 3.5 means "somewhat" or more


def load_items(path=RAW) -> pd.DataFrame:
    raw = pd.read_csv(path)
    keys = ["global_context_name", "global_speaker", "response_text"]
    items = (
        raw.groupby(keys, sort=False)
        .agg(
            context_type=("context_type", "first"),
            context_text=("context_text", "first"),
            relationship=("interlocutor_relationship", "first"),
            speaker_score=("sarcasm_score_by_speaker", "first"),
            eval_mean=("sarcasm_score_by_evaluator", "mean"),
            eval_sd=("sarcasm_score_by_evaluator", "std"),
            eval_n=("sarcasm_score_by_evaluator", "size"),
            eval_scores=("sarcasm_score_by_evaluator", lambda s: " ".join(map(str, s))),
            # share of evaluators who individually gave 4-6
            eval_share_sarc=("sarcasm_score_by_evaluator", lambda s: float((s >= 4).mean())),
        )
        .reset_index()
        .rename(columns={"global_context_name": "context_id", "global_speaker": "speaker_id"})
    )
    items.insert(0, "item_id", np.arange(len(items)))
    items["label_perceived"] = (items["eval_mean"] >= THRESHOLD).astype(int)
    items["label_intended"] = (items["speaker_score"] >= 4).astype(int)
    return items


def split_by_speaker(items: pd.DataFrame) -> pd.DataFrame:
    """10 stratified folds grouped by speaker: fold 0 = test, fold 1 = val, rest = train."""
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold = np.empty(len(items), dtype=int)
    # Stratify on label x relationship x context type, so each split has a similar
    # mix of sarcastic/non-sarcastic items, friend/colleague scenarios and
    # sarcasm-prompting/neutral scenarios (the closest thing CSC has to "types").
    strata = (items["label_perceived"].astype(str) + "_" + items["relationship"]
              + "_" + items["context_type"])
    for k, (_, idx) in enumerate(sgkf.split(items, strata, items["speaker_id"])):
        fold[idx] = k
    items = items.copy()
    items["split"] = np.select([fold == 0, fold == 1], ["test", "val"], default="train")
    return items


def describe(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in items.groupby("split"):
        rows.append({
            "split": name,
            "items": len(d),
            "speakers": d.speaker_id.nunique(),
            "% sarcastic (perceived)": round(100 * d.label_perceived.mean(), 1),
            "% sarcastic (intended)": round(100 * d.label_intended.mean(), 1),
            "% sarcasm-prompting contexts": round(100 * (d.context_type == "non_neutral").mean(), 1),
            "% best-friend contexts": round(100 * (d.relationship == "best_friend").mean(), 1),
            "mean evaluator score": round(d.eval_mean.mean(), 2),
        })
    return pd.DataFrame(rows).set_index("split").loc[["train", "val", "test"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = split_by_speaker(load_items())
    # sanity check: no speaker in more than one split
    assert items.groupby("speaker_id").split.nunique().max() == 1
    items.to_csv(OUT / "csc_items.csv", index=False)
    summary = describe(items)
    summary.to_csv(ROOT / "results" / "split_summary.csv")
    print(f"{len(items)} responses written to {OUT / 'csc_items.csv'}")
    print(summary.to_string())


if __name__ == "__main__":
    main()

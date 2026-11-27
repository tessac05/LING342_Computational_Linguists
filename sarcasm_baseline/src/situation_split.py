"""Milestone 5: a second train/val/test split that holds out whole SITUATIONS.

In Milestone 4 the context model lost most of its advantage when test situations
were new. Every speaker answered the same situations, so the main split (by
speaker) tests new people on familiar situations. This split tests both models
on situations they have never seen.

Some situation texts are near-duplicates (the same scenario reworded for the
friend vs colleague version, e.g. "the room" vs "the office"). We first merge
texts with TF-IDF cosine similarity >= 0.5 into one scenario, plus one pair
that is clearly the same scenario but scores lower (inviting friends along),
giving 62 scenarios. Scenarios are then split 70/10/20 train/val/test,
stratified on label x context type.

Output: data/processed/situation_split.csv  (item_id, scenario_id, split_sit)

Usage:  python src/situation_split.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def scenario_ids(texts):
    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts)
    adj = cosine_similarity(X) >= 0.5
    # same scenario, reworded more heavily
    a = [i for i, t in enumerate(texts) if t.startswith("Steve and you are hanging out, and he")]
    for i in a:
        for j in a:
            adj[i, j] = True
    _, lab = connected_components(adj)
    return dict(zip(texts, lab))


def main():
    items = pd.read_csv(ROOT / "data" / "processed" / "csc_items.csv")
    texts = items.context_text.drop_duplicates().tolist()
    items["scenario_id"] = items.context_text.map(scenario_ids(texts))
    strata = items.label_perceived.astype(str) + "_" + items.context_type
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold = np.empty(len(items), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(items, strata, items.scenario_id)):
        fold[idx] = k
    items["split_sit"] = np.select([fold <= 1, fold == 2], ["test", "val"], default="train")
    assert items.groupby("scenario_id").split_sit.nunique().max() == 1
    items[["item_id", "scenario_id", "split_sit"]].to_csv(
        ROOT / "data" / "processed" / "situation_split.csv", index=False)
    summ = items.groupby("split_sit").agg(
        responses=("item_id", "size"), scenarios=("scenario_id", "nunique"),
        pct_sarcastic=("label_perceived", "mean"),
        pct_prompting=("context_type", lambda s: (s == "non_neutral").mean()))
    summ[["pct_sarcastic", "pct_prompting"]] = (100 * summ[["pct_sarcastic", "pct_prompting"]]).round(1)
    summ = summ.loc[["train", "val", "test"]]
    summ.to_csv(ROOT / "results" / "situation_split_summary.csv")
    print(f"{items.scenario_id.nunique()} scenarios\n", summ.to_string())


if __name__ == "__main__":
    main()

"""Optional: our own annotation sanity check (instructor's suggestion).

1) python src/annotation_check.py sample
   Writes data/annotation/annotation_sample.csv: 150 responses from the TEST
   split, stratified by context type and perceived label, with the gold
   labels hidden. Each team member copies the file, fills in the `my_score`
   column (1-6, same scale as CSC) and saves it as
   data/annotation/scores_<name>.csv.

   Scale: 1 not at all, 2 mostly not, 3 not so much, 4 somewhat, 5 mostly, 6 completely

2) python src/annotation_check.py agree
   Computes Cohen's kappa (binarised at >= 4) between every pair of team
   members, and between each member and the CSC speaker / evaluator labels.
"""
import itertools
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotation"


def sample(n=150, seed=7):
    items = pd.read_csv(ROOT / "data" / "processed" / "csc_items.csv")
    te = items[items.split == "test"]
    s = (te.groupby(["context_type", "label_perceived"], group_keys=False)
           .apply(lambda g: g.sample(min(len(g), max(1, round(n * len(g) / len(te)))), random_state=seed)))
    s = s.sample(frac=1, random_state=seed)
    ANN.mkdir(parents=True, exist_ok=True)
    s[["item_id", "context_text", "relationship", "response_text"]].assign(my_score="").to_csv(
        ANN / "annotation_sample.csv", index=False)
    print(f"Wrote {len(s)} items to {ANN / 'annotation_sample.csv'}")


def agree():
    items = pd.read_csv(ROOT / "data" / "processed" / "csc_items.csv").set_index("item_id")
    files = sorted(ANN.glob("scores_*.csv"))
    if not files:
        sys.exit("No data/annotation/scores_<name>.csv files found yet.")
    ours = {f.stem.replace("scores_", ""): pd.read_csv(f).set_index("item_id")["my_score"] for f in files}
    df = pd.DataFrame(ours)
    bad = ~(df.isin(range(1, 7)) | df.isna())
    if bad.any().any():
        sys.exit(f"my_score must be a whole number from 1 to 6. Check: {', '.join(bad.columns[bad.any()])}")
    df = df.dropna()
    bin_ = (df >= 4).astype(int)
    rows = []
    for a, b in itertools.combinations(bin_.columns, 2):
        rows.append({"pair": f"{a} vs {b}", "kappa": cohen_kappa_score(bin_[a], bin_[b])})
    for a in bin_.columns:
        rows.append({"pair": f"{a} vs CSC evaluators",
                     "kappa": cohen_kappa_score(bin_[a], items.loc[bin_.index, "label_perceived"])})
        rows.append({"pair": f"{a} vs CSC speaker",
                     "kappa": cohen_kappa_score(bin_[a], items.loc[bin_.index, "label_intended"])})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(ROOT / "results" / "our_annotation_agreement.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    {"sample": sample, "agree": agree}[sys.argv[1] if len(sys.argv) > 1 else "sample"]()

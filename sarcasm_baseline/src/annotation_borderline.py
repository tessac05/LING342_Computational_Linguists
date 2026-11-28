"""Compare our annotations, the baseline and the fine-tuned model with the
evaluator label on the 150-response annotation sample, for all responses,
clear ones, and borderline ones (mean evaluator score within 0.5 of the 3.5 cut-off).

Each cell is % agreement with the evaluator label (Cohen's kappa). Our scores
count as sarcastic at 4 or more, as in annotation_check.py.

Needs data/annotation/scores_<name>.csv and results/comparison_predictions_speaker.csv
(written by compare.py).

Usage:  python src/annotation_borderline.py
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
preds = pd.read_csv(RES / "comparison_predictions_speaker.csv")

rows = []
for f in sorted((ROOT / "data" / "annotation").glob("scores_*.csv")):
    d = pd.read_csv(f)[["item_id", "my_score"]].dropna().merge(preds, on="item_id")
    d["ours"] = (d.my_score >= 4).astype(int)
    border = (d.eval_mean - 3.5).abs() <= 0.5
    for group, g in [("All", d), ("Clear", d[~border]), ("Borderline", d[border])]:
        row = {"annotator": f.stem.replace("scores_", ""), "responses": group, "n": len(g),
               "% sarcastic": round(100 * g.label_perceived.mean())}
        for col, name in [("ours", "our annotations"), ("pred_base", "baseline"), ("pred_ft", "fine-tuned")]:
            agree = 100 * (g[col] == g.label_perceived).mean()
            row[name] = f"{agree:.0f}% ({cohen_kappa_score(g[col], g.label_perceived):.2f})"
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(RES / "annotation_borderline.csv", index=False)
print(out.to_string(index=False))

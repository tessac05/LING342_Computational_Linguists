"""Milestone 5: can each model tell sarcastic from literal replies to the SAME situation?

For each scenario (situation setting) or situation text (speaker setting) we
compute ROC-AUC using only the responses to that situation, then average across
situations (weighted by size). 0.5 = the model cannot separate responses within
a situation; any skill it has then comes only from scoring whole situations.
Also writes per-scenario sarcasm rates (true vs predicted) for the situation test.

Usage: python src/within_situation.py   (after compare.py)
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr

RES = Path(__file__).resolve().parents[1] / "results"
rows, per = [], []
for setting, key in [("speaker", "context_text"), ("situation", "scenario_id")]:
    d = pd.read_csv(RES / f"comparison_predictions_{setting}.csv")
    g = d.groupby(key)
    for m in ["base", "ft"]:
        aucs, ws = [], []
        for _, s in g:
            if s.label_perceived.nunique() == 2:
                aucs.append(roc_auc_score(s.label_perceived, s[f"prob_{m}"])); ws.append(len(s))
        rate = g.agg(true=("label_perceived", "mean"), pred=(f"pred_{m}", "mean"))
        rows.append({"test setting": setting, "model": m, "situations": len(aucs),
                     "mean within-situation ROC-AUC": np.average(aucs, weights=ws),
                     "correlation of true vs predicted sarcasm rate across situations": pearsonr(rate.true, rate.pred)[0]})
    if setting == "situation":
        t = g.agg(n=("item_id", "size"), situation=("context_text", lambda s: s.iloc[0][:70]),
                  true_pct=("label_perceived", "mean"), base_pred_pct=("pred_base", "mean"), ft_pred_pct=("pred_ft", "mean"))
        t[["true_pct", "base_pred_pct", "ft_pred_pct"]] *= 100
        t.round(1).sort_values("true_pct", ascending=False).to_csv(RES / "situation_test_by_scenario.csv")
        print(t.round(1).sort_values("true_pct", ascending=False).to_string())
out = pd.DataFrame(rows).round(3)
out.to_csv(RES / "within_situation.csv", index=False)
print(out.to_string(index=False))

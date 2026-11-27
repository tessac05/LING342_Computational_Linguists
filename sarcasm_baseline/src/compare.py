"""Milestone 5: compare the Milestone 4 baseline with the fine-tuned transformer.

Models
  baseline   : frozen BERT (situation + response) vector + logistic regression
               (re-fit and re-tuned on each split, same code as Milestone 4)
  fine-tuned : distilroberta-base fine-tuned on situation + response (finetune.py)

Two test settings
  speaker   : unseen speakers, familiar situations (Milestone 4 split; 672 test items)
  situation : unseen situations (situation_split.py; 1,571 test items)

Outputs (results/):
  comparison_metrics.csv     main table, both models x both settings
  comparison_paired.csv      F1 difference with 95% cluster-bootstrap CI, McNemar test
  comparison_breakdowns.csv  accuracy by situation type, disagreement, length, emotion
  emotion_analysis.csv       error rates by emotion intensity and top emotion
  comparison.md              all of the above plus examples where the models disagree

Usage:  python src/compare.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 42
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def load():
    items = pd.read_csv(ROOT / "data" / "processed" / "csc_items.csv")
    items = items.merge(pd.read_csv(ROOT / "data" / "processed" / "situation_split.csv"), on="item_id")
    items = items.merge(pd.read_csv(ROOT / "data" / "processed" / "emotion_scores.csv"), on="item_id")
    X = np.load(ROOT / "embeddings" / "bert_context_pair.npy")
    return items, X


def baseline_probs(items, X, split_col):
    y = items.label_perceived.values
    tr, va, te = (np.where(items[split_col] == s)[0] for s in ["train", "val", "test"])
    best = (-1, None)
    for C in C_GRID:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED))
        f = f1_score(y[va], m.fit(X[tr], y[tr]).predict(X[va]))
        if f > best[0]:
            best = (f, C)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], class_weight="balanced", max_iter=3000, random_state=SEED))
    m.fit(X[tr], y[tr])
    return pd.DataFrame({"item_id": items.item_id.values[te], "prob": m.predict_proba(X[te])[:, 1]}), best[1]


def scores(y, p, prob):
    return {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
            "f1_sarcastic": f1_score(y, p, zero_division=0), "macro_f1": f1_score(y, p, average="macro"),
            "accuracy": accuracy_score(y, p), "roc_auc": roc_auc_score(y, prob)}


def cluster_boot(y, pa, pb, clusters, n=2000):
    rng = np.random.default_rng(SEED)
    uniq = np.unique(clusters)
    idx_by = {c: np.where(clusters == c)[0] for c in uniq}
    fa, fb, d = [], [], []
    for _ in range(n):
        idx = np.concatenate([idx_by[c] for c in rng.choice(uniq, len(uniq), replace=True)])
        a, b = f1_score(y[idx], pa[idx], zero_division=0), f1_score(y[idx], pb[idx], zero_division=0)
        fa.append(a); fb.append(b); d.append(b - a)
    q = lambda v: np.percentile(v, [2.5, 97.5])
    return q(fa), q(fb), q(d), float(np.mean(np.array(d) <= 0))


def short(t, n=150):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[: n - 1] + "…"


def examples(d, mask, sort, k=6):
    sub = d[mask].sort_values(sort, ascending=False).drop_duplicates("response_text").head(k)
    return "\n".join(
        f"- **\"{short(r.response_text)}\"**  \n  Situation ({r.context_type}): {short(r.context_text, 130)}  \n"
        f"  Gold: {'sarcastic' if r.label_perceived else 'not sarcastic'} (evaluators {r.eval_scores}, mean {r.eval_mean:.2f}) | "
        f"baseline P={r.prob_base:.2f} | fine-tuned P={r.prob_ft:.2f} | top emotion: {r.top_emotion} ({1 - r.emo_neutral:.2f} intensity)"
        for r in sub.itertuples())


def rates(d, by):
    rows = []
    for g, s in d.groupby(by, observed=True):
        row = {"group": g, "n": len(s), "% sarcastic": round(100 * s.label_perceived.mean(), 1)}
        for m in ["base", "ft"]:
            neg, pos = s[s.label_perceived == 0], s[s.label_perceived == 1]
            row[f"{m} acc %"] = round(100 * (s[f"pred_{m}"] == s.label_perceived).mean(), 1)
            row[f"{m} false-pos %"] = round(100 * neg[f"pred_{m}"].mean(), 1) if len(neg) else np.nan
            row[f"{m} miss %"] = round(100 * (1 - pos[f"pred_{m}"].mean()), 1) if len(pos) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    items, X = load()
    md = ["# Milestone 5 comparison: frozen-BERT baseline vs fine-tuned DistilRoBERTa\n"]
    metric_rows, paired_rows, all_d = [], [], {}
    for setting, split_col, cluster_col in [("speaker", "split", "speaker_id"), ("situation", "split_sit", "scenario_id")]:
        base, C = baseline_probs(items, X, split_col)
        ft = pd.read_csv(RES / f"finetune_{setting}_test.csv")
        d = items.merge(base.rename(columns={"prob": "prob_base"}), on="item_id").merge(
            ft.rename(columns={"prob": "prob_ft"}), on="item_id")
        d["pred_base"], d["pred_ft"] = (d.prob_base >= 0.5).astype(int), (d.prob_ft >= 0.5).astype(int)
        d["pred_rule"] = (d.context_type == "non_neutral").astype(int)
        y = d.label_perceived.values
        for name, col in [("situation-type rule", "rule"), ("baseline (frozen BERT + LR)", "base"), ("fine-tuned DistilRoBERTa", "ft")]:
            prob = d[f"prob_{col}"] if col != "rule" else d.pred_rule
            r = {"test setting": setting, "model": name, "n": len(d), **scores(y, d[f"pred_{col}"].values, prob)}
            if col != "rule":
                r["spearman_vs_mean_score"] = spearmanr(d[f"prob_{col}"], d.eval_mean)[0]
            metric_rows.append(r)
        ca, cb, cd, p_boot = cluster_boot(y, d.pred_base.values, d.pred_ft.values, d[cluster_col].values)
        b_only = int(((d.pred_base == y) & (d.pred_ft != y)).sum())
        f_only = int(((d.pred_ft == y) & (d.pred_base != y)).sum())
        paired_rows.append({"test setting": setting, "baseline C": C,
                            "baseline F1 95% CI": f"{ca[0]:.3f}-{ca[1]:.3f}", "fine-tuned F1 95% CI": f"{cb[0]:.3f}-{cb[1]:.3f}",
                            "F1 difference 95% CI": f"{cd[0]:+.3f} to {cd[1]:+.3f}", "share of resamples with no gain": round(p_boot, 3),
                            "only baseline right": b_only, "only fine-tuned right": f_only,
                            "McNemar p": binomtest(f_only, b_only + f_only).pvalue})
        all_d[setting] = d
        d.to_csv(RES / f"comparison_predictions_{setting}.csv", index=False)
    metrics = pd.DataFrame(metric_rows).round(3)
    paired = pd.DataFrame(paired_rows)
    metrics.to_csv(RES / "comparison_metrics.csv", index=False)
    paired.to_csv(RES / "comparison_paired.csv", index=False)
    md += ["## Main results (perceived labels, threshold 0.5)\n", metrics.to_markdown(index=False),
           "\n\n## Paired comparison (bootstrap resamples whole speakers / scenarios)\n", paired.to_markdown(index=False)]

    # ---------------- breakdowns (speaker setting is the main one)
    bd = []
    for setting, d in all_d.items():
        d["disagreement"] = pd.cut(d.eval_sd, [-0.01, 0.75, 1.25, 1.75, 10], labels=["low", "medium", "high", "very high"])
        d["length"] = pd.cut(d.response_text.str.split().str.len(), [0, 4, 9, 15, 200], labels=["1-4 words", "5-9", "10-15", "16+"])
        d["intensity"] = pd.cut(d.emotion_intensity, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["low (<0.33)", "mid", "high (>0.67)"])
        for by in ["context_type", "disagreement", "length", "intensity", "top_emotion"]:
            t = rates(d, by).assign(**{"test setting": setting, "breakdown": by})
            bd.append(t)
            if setting == "speaker" or by in ["context_type", "intensity"]:
                md += [f"\n\n### {setting} setting, by {by}\n", t.drop(columns=["test setting", "breakdown"]).to_markdown(index=False)]
    pd.concat(bd).to_csv(RES / "comparison_breakdowns.csv", index=False)

    # ---------------- emotion hypothesis
    md.append("\n\n## Emotion hypothesis (instructor feedback)\n")
    erows = []
    for setting, d in all_d.items():
        for m in ["base", "ft"]:
            neg, pos = d[d.label_perceived == 0], d[d.label_perceived == 1]
            erows.append({"test setting": setting, "model": m,
                          "intensity: false positives": neg[neg[f"pred_{m}"] == 1].emotion_intensity.mean(),
                          "intensity: true negatives": neg[neg[f"pred_{m}"] == 0].emotion_intensity.mean(),
                          "intensity: missed sarcasm": pos[pos[f"pred_{m}"] == 0].emotion_intensity.mean(),
                          "intensity: caught sarcasm": pos[pos[f"pred_{m}"] == 1].emotion_intensity.mean(),
                          "spearman(model prob, intensity)": spearmanr(d[f"prob_{m}"], d.emotion_intensity)[0],
                          "spearman(gold mean, intensity)": spearmanr(d.eval_mean, d.emotion_intensity)[0],
                          "spearman(model prob, intensity | not sarcastic)": spearmanr(neg[f"prob_{m}"], neg.emotion_intensity)[0]})
    emo = pd.DataFrame(erows).round(3)
    emo.to_csv(RES / "emotion_analysis.csv", index=False)
    md.append(emo.to_markdown(index=False))

    # ---------------- examples where the models disagree (speaker setting)
    d = all_d["speaker"]
    y = d.label_perceived
    d["gap"] = (d.prob_ft - d.prob_base).abs()
    md += ["\n\n## Examples (speaker setting)\n",
           "### Fine-tuned right, baseline wrong: sarcasm caught only by fine-tuned\n",
           examples(d, (y == 1) & (d.pred_ft == 1) & (d.pred_base == 0), "gap"),
           "\n\n### Fine-tuned right, baseline wrong: false alarm removed by fine-tuning\n",
           examples(d, (y == 0) & (d.pred_ft == 0) & (d.pred_base == 1), "gap"),
           "\n\n### Baseline right, fine-tuned wrong: sarcasm missed by fine-tuned\n",
           examples(d, (y == 1) & (d.pred_ft == 0) & (d.pred_base == 1), "gap"),
           "\n\n### Baseline right, fine-tuned wrong: new false alarms\n",
           examples(d, (y == 0) & (d.pred_ft == 1) & (d.pred_base == 0), "gap"),
           "\n\n### Both wrong: missed by both (most confident)\n",
           examples(d, (y == 1) & (d.pred_ft == 0) & (d.pred_base == 0), "eval_mean"),
           "\n\n### Both wrong: false alarm by both\n",
           examples(d, (y == 0) & (d.pred_ft == 1) & (d.pred_base == 1), "prob_ft")]
    ds = all_d["situation"]
    ds["gap"] = (ds.prob_ft - ds.prob_base).abs()
    ys = ds.label_perceived
    md += ["\n\n## Examples (unseen situations)\n",
           "### Fine-tuned right, baseline wrong\n",
           examples(ds, (ds.pred_ft == ys) & (ds.pred_base != ys), "gap"),
           "\n\n### Baseline right, fine-tuned wrong\n",
           examples(ds, (ds.pred_base == ys) & (ds.pred_ft != ys), "gap")]
    (RES / "comparison.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

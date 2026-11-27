"""Step 3: train the baselines, tune on validation, evaluate on test.

Models (all scikit-learn, all on the same speaker-level split):
  majority        - always predicts "not sarcastic"
  context_type    - predicts "sarcastic" whenever the scenario was designed to
                    prompt sarcasm (uses no response text at all)
  tfidf_lr        - TF-IDF word 1-2 grams + logistic regression
  bert_lr         - frozen BERT mean-pooled response vector + logistic regression
  bert_ctx_lr     - frozen BERT vector of (context, response) + logistic regression
                    (main baseline)

Logistic regression uses class_weight="balanced" because only ~28% of items are
sarcastic. The regularisation strength C is chosen on the validation split by
F1 on the sarcastic class; the model is then evaluated once on test.

Outputs (results/):
  test_metrics.csv          main table, perceived and intended labels
  cross_label_metrics.csv   train on one label source, test on the other
  subgroup_metrics.csv      main model by context type and relationship
  cv_split_regimes.csv      5-fold CV: random vs speaker-grouped vs context-grouped
  regression_metrics.csv    predicting the mean evaluator score directly
  human_reference.csv       how well one evaluator agrees with the others
  test_predictions.csv      per-item predictions of the main model (for error analysis)

Usage:  python src/train_eval.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 42
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
LABELS = {"perceived": "label_perceived", "intended": "label_intended"}


# ---------------------------------------------------------------- features
def load():
    items = pd.read_csv(ROOT / "data" / "processed" / "csc_items.csv")
    feats = {
        "bert_lr": np.load(ROOT / "embeddings" / "bert_response.npy"),
        "bert_ctx_lr": np.load(ROOT / "embeddings" / "bert_context_pair.npy"),
    }
    return items, feats


def make_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=3000, random_state=SEED))


def make_tfidf_lr(C):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True, sublinear_tf=True),
        LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED))


def get_X(name, items, feats, idx):
    if name == "tfidf_lr":
        return items.response_text.values[idx]
    return feats[name][idx]


def builder(name):
    return make_tfidf_lr if name == "tfidf_lr" else make_lr


TFIDF_C = [0.1, 0.3, 1, 3, 10, 30]


# ---------------------------------------------------------------- metrics
def scores(y, pred, prob=None):
    out = {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1_sarcastic": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y, pred),
    }
    out["roc_auc"] = roc_auc_score(y, prob) if prob is not None else np.nan
    return out


def speaker_bootstrap_ci(y, pred, speakers, n=1000, seed=SEED):
    """95% CI for sarcastic-class F1, resampling whole speakers (not items)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(speakers)
    by_spk = {s: np.where(speakers == s)[0] for s in uniq}
    vals = []
    for _ in range(n):
        idx = np.concatenate([by_spk[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        vals.append(f1_score(y[idx], pred[idx], zero_division=0))
    return np.percentile(vals, [2.5, 97.5])


# ---------------------------------------------------------------- tuning
def tune_and_fit(name, items, feats, y, tr, va):
    grid = TFIDF_C if name == "tfidf_lr" else C_GRID
    best = (-1, None)
    for C in grid:
        m = builder(name)(C).fit(get_X(name, items, feats, tr), y[tr])
        f = f1_score(y[va], m.predict(get_X(name, items, feats, va)))
        if f > best[0]:
            best = (f, C)
    model = builder(name)(best[1]).fit(get_X(name, items, feats, tr), y[tr])
    return model, best[1], best[0]


# ---------------------------------------------------------------- experiments
def main_table(items, feats):
    tr = np.where(items.split == "train")[0]
    va = np.where(items.split == "val")[0]
    te = np.where(items.split == "test")[0]
    spk = items.speaker_id.values
    rows, fitted = [], {}
    for lab_name, col in LABELS.items():
        y = items[col].values
        # trivial baselines
        rows.append({"label": lab_name, "model": "majority", "C": None,
                     **scores(y[te], np.zeros(len(te), int))})
        ctx_pred = (items.context_type.values[te] == "non_neutral").astype(int)
        rows.append({"label": lab_name, "model": "context_type", "C": None,
                     **scores(y[te], ctx_pred)})
        for name in ["tfidf_lr", "bert_lr", "bert_ctx_lr"]:
            model, C, val_f1 = tune_and_fit(name, items, feats, y, tr, va)
            Xte = get_X(name, items, feats, te)
            prob = model.predict_proba(Xte)[:, 1]
            pred = (prob >= 0.5).astype(int)
            lo, hi = speaker_bootstrap_ci(y[te], pred, spk[te])
            rows.append({"label": lab_name, "model": name, "C": C, "val_f1": val_f1,
                         **scores(y[te], pred, prob), "f1_ci_low": lo, "f1_ci_high": hi})
            fitted[(lab_name, name)] = (model, prob, pred)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "test_metrics.csv", index=False)
    return df, fitted, te


def cross_label(items, fitted, te):
    rows = []
    for train_lab in LABELS:
        _, prob, pred = fitted[(train_lab, "bert_ctx_lr")]
        for test_lab, col in LABELS.items():
            rows.append({"trained_on": train_lab, "tested_on": test_lab,
                         **scores(items[col].values[te], pred, prob)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "cross_label_metrics.csv", index=False)
    return df


def subgroups(items, fitted, te):
    _, prob, pred = fitted[("perceived", "bert_ctx_lr")]
    sub = items.iloc[te].assign(pred=pred, prob=prob)
    rows = []
    for col in ["context_type", "relationship"]:
        for val, d in sub.groupby(col):
            y = d.label_perceived.values
            rows.append({"group": f"{col}={val}", "n": len(d), "% sarcastic": 100 * y.mean(),
                         **scores(y, d.pred.values, d.prob.values if len(set(y)) > 1 else None)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "subgroup_metrics.csv", index=False)
    return df


def cv_regimes(items, feats, best_C):
    """Same models, three ways of building folds, to show how much leakage inflates scores."""
    y = items.label_perceived.values
    regimes = {
        "random (items shuffled)": StratifiedKFold(5, shuffle=True, random_state=SEED).split(items, y),
        "grouped by speaker": StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(items, y, items.speaker_id),
        "grouped by context": GroupKFold(5).split(items, y, items.context_text),
    }
    rows = []
    for regime, folds in regimes.items():
        folds = list(folds)
        for name in ["tfidf_lr", "bert_lr", "bert_ctx_lr"]:
            f1s = []
            for tr, te in folds:
                m = builder(name)(best_C[name]).fit(get_X(name, items, feats, tr), y[tr])
                f1s.append(f1_score(y[te], m.predict(get_X(name, items, feats, te))))
            rows.append({"split_regime": regime, "model": name,
                         "f1_mean": np.mean(f1s), "f1_sd": np.std(f1s)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "cv_split_regimes.csv", index=False)
    return df


def regression(items, feats):
    tr = np.where(items.split == "train")[0]
    va = np.where(items.split == "val")[0]
    te = np.where(items.split == "test")[0]
    rows = []
    for target, col in [("perceived (mean evaluator score)", "eval_mean"),
                        ("intended (speaker score)", "speaker_score")]:
        y = items[col].values.astype(float)
        X = feats["bert_ctx_lr"]
        best = (-1, None)
        for a in [1, 10, 100, 1000, 3000, 10000]:
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X[tr], y[tr])
            r = spearmanr(y[va], m.predict(X[va]))[0]
            if r > best[0]:
                best = (r, a)
        m = make_pipeline(StandardScaler(), Ridge(alpha=best[1])).fit(X[tr], y[tr])
        p = np.clip(m.predict(X[te]), 1, 6)
        rows.append({"target": target, "alpha": best[1], "spearman": spearmanr(y[te], p)[0],
                     "pearson": pearsonr(y[te], p)[0], "mae": mean_absolute_error(y[te], p),
                     "mae_predict_train_mean": mean_absolute_error(y[te], np.full(len(te), y[tr].mean()))})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "regression_metrics.csv", index=False)
    return df


def human_reference(items):
    """Leave-one-evaluator-out: treat each evaluator in turn as a 'model' and score
    them against the mean of the remaining evaluators (binarised at 3.5).
    Also scores each speaker's own label against the evaluator label."""
    te = items[items.split == "test"]
    y_true, y_pred = [], []
    for s in te.eval_scores:
        sc = np.array(list(map(int, s.split())))
        for j in range(len(sc)):
            rest = np.delete(sc, j).mean()
            y_true.append(int(rest >= 3.5))
            y_pred.append(int(sc[j] >= 4))
    rows = [{"reference": "one evaluator vs mean of the other evaluators",
             **scores(np.array(y_true), np.array(y_pred))},
            {"reference": "speaker's own label vs evaluator label",
             **scores(te.label_perceived.values, te.label_intended.values)}]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "human_reference.csv", index=False)
    return df


def main():
    pd.set_option("display.width", 200, "display.precision", 3)
    items, feats = load()
    table, fitted, te = main_table(items, feats)
    print("\n=== Test set (speaker-held-out) ===\n", table.to_string(index=False))
    print("\n=== Cross-label ===\n", cross_label(items, fitted, te).to_string(index=False))
    print("\n=== Subgroups (perceived, bert_ctx_lr) ===\n", subgroups(items, fitted, te).to_string(index=False))
    best_C = {r.model: r.C for r in table[table.label == "perceived"].itertuples() if r.C}
    print("\n=== 5-fold CV under different split regimes ===\n", cv_regimes(items, feats, best_C).to_string(index=False))
    print("\n=== Regression ===\n", regression(items, feats).to_string(index=False))
    print("\n=== Human reference (test items) ===\n", human_reference(items).to_string(index=False))

    _, prob, pred = fitted[("perceived", "bert_ctx_lr")]
    _, prob_r, pred_r = fitted[("perceived", "bert_lr")]
    out = items.iloc[te].copy()
    out["prob_ctx"], out["pred_ctx"] = prob, pred
    out["prob_resp_only"], out["pred_resp_only"] = prob_r, pred_r
    out.to_csv(RES / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()

"""Step 4: qualitative / error analysis of the main baseline (bert_ctx_lr, perceived labels).

Reads results/test_predictions.csv (written by train_eval.py) and writes
results/error_analysis.md with:
  * example responses for each cell of the confusion matrix
  * error rates broken down by annotator disagreement, distance from the
    cut-off, response length, surface cues, context type and relationship
  * cases where adding the context changed the prediction
  * intended-vs-perceived mismatches
  * per-speaker spread

Usage:  python src/error_analysis.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

CUES = {
    "exclamation mark": r"!",
    "question mark": r"\?",
    "ellipsis": r"\.\.\.|…",
    "interjection (oh/wow/ah/well)": r"\b(oh+|wow|ah+|well)\b",
    "positive evaluative word": r"\b(great|nice|good|wonderful|amazing|perfect|brilliant|love|lovely|awesome|fantastic|congrat\w*|impressive|genius)\b",
    "laughter (haha/lol)": r"\b(ha(ha)+|lol|lmao|hehe)\b",
    "intensifier (so/really/totally/sure)": r"\b(so|really|totally|sure|definitely|clearly|obviously)\b",
}


def short(t, n=160):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[: n - 1] + "…"


def rate_table(d, by, name):
    g = d.groupby(by, observed=True)
    t = pd.DataFrame({
        "n": g.size(),
        "% truly sarcastic": 100 * g.label_perceived.mean(),
        "% predicted sarcastic": 100 * g.pred_ctx.mean(),
        "accuracy %": 100 * g.correct.mean(),
        "false-pos rate %": 100 * g.apply(lambda x: (x.pred_ctx[x.label_perceived == 0] == 1).mean(), include_groups=False),
        "false-neg rate %": 100 * g.apply(lambda x: (x.pred_ctx[x.label_perceived == 1] == 0).mean(), include_groups=False),
    }).round(1)
    t.index.name = name
    return t


def examples(d, mask, sort_col, ascending, k=6):
    sub = d[mask].sort_values(sort_col, ascending=ascending).drop_duplicates("response_text").head(k)
    lines = []
    for r in sub.itertuples():
        lines.append(
            f"- **\"{short(r.response_text)}\"**  \n"
            f"  Context ({r.context_type}, {r.relationship}): {short(r.context_text, 140)}  \n"
            f"  P(sarcastic)={r.prob_ctx:.2f} | evaluator scores: {r.eval_scores} (mean {r.eval_mean:.2f}) | speaker's own score: {r.speaker_score}"
        )
    return "\n".join(lines)


def main():
    d = pd.read_csv(RES / "test_predictions.csv")
    d["correct"] = (d.pred_ctx == d.label_perceived).astype(int)
    d["outcome"] = np.select(
        [(d.label_perceived == 1) & (d.pred_ctx == 1), (d.label_perceived == 0) & (d.pred_ctx == 1),
         (d.label_perceived == 1) & (d.pred_ctx == 0)], ["TP", "FP", "FN"], default="TN")
    d["n_words"] = d.response_text.str.split().str.len()
    md = ["# Error analysis: BERT (context + response) + logistic regression, perceived labels, test set\n"]

    md.append("## Confusion matrix\n")
    md.append(d.outcome.value_counts().reindex(["TP", "FP", "FN", "TN"]).to_frame("count").to_markdown())

    md.append("\n\n## Examples\n")
    md.append("### Correct: confidently sarcastic (true positives)\n" +
              examples(d, d.outcome == "TP", "prob_ctx", False))
    md.append("\n\n### Correct: confidently literal (true negatives) in sarcasm-prompting contexts\n" +
              examples(d, (d.outcome == "TN") & (d.context_type == "non_neutral"), "prob_ctx", True))
    md.append("\n\n### Wrong: false positives (model says sarcastic, evaluators did not)\n" +
              examples(d, d.outcome == "FP", "prob_ctx", False))
    md.append("\n\n### Wrong: false negatives (evaluators said sarcastic, model did not)\n" +
              examples(d, d.outcome == "FN", "prob_ctx", True))

    md.append("\n\n## Trends\n")
    d["disagreement"] = pd.cut(d.eval_sd, [-0.01, 0.75, 1.25, 1.75, 10],
                               labels=["low (sd<=0.75)", "medium (0.75-1.25)", "high (1.25-1.75)", "very high (>1.75)"])
    md.append("### By evaluator disagreement (sd of the 4-6 evaluator scores)\n")
    md.append(rate_table(d, "disagreement", "evaluator disagreement").to_markdown())

    d["distance"] = pd.cut((d.eval_mean - 3.5).abs(), [-0.01, 0.5, 1.0, 1.5, 3],
                           labels=["<=0.5 from cut-off", "0.5-1.0", "1.0-1.5", ">1.5"])
    md.append("\n\n### By how far the mean evaluator score is from the 3.5 cut-off\n")
    md.append(rate_table(d, "distance", "distance from cut-off").to_markdown())

    d["length"] = pd.cut(d.n_words, [0, 4, 9, 15, 200], labels=["1-4 words", "5-9", "10-15", "16+"])
    md.append("\n\n### By response length\n")
    md.append(rate_table(d, "length", "length").to_markdown())

    md.append("\n\n### By context type and relationship\n")
    md.append(rate_table(d, "context_type", "context type").to_markdown())
    md.append("\n\n" + rate_table(d, "relationship", "relationship").to_markdown())

    md.append("\n\n### Surface cues: how often the model says 'sarcastic' when a cue is present\n")
    rows = []
    for name, pat in CUES.items():
        has = d.response_text.str.contains(pat, flags=re.I, regex=True)
        for flag, sub in [("present", d[has]), ("absent", d[~has])]:
            neg = sub[sub.label_perceived == 0]
            pos = sub[sub.label_perceived == 1]
            rows.append({"cue": name, "cue present?": flag, "n": len(sub),
                         "% truly sarcastic": round(100 * sub.label_perceived.mean(), 1),
                         "% predicted sarcastic": round(100 * sub.pred_ctx.mean(), 1),
                         "false-pos rate %": round(100 * neg.pred_ctx.mean(), 1) if len(neg) else np.nan,
                         "false-neg rate %": round(100 * (1 - pos.pred_ctx.mean()), 1) if len(pos) else np.nan})
    md.append(pd.DataFrame(rows).to_markdown(index=False))

    md.append("\n\n## Did adding the context help?\n")
    fixed = d[(d.pred_resp_only != d.label_perceived) & (d.pred_ctx == d.label_perceived)]
    broke = d[(d.pred_resp_only == d.label_perceived) & (d.pred_ctx != d.label_perceived)]
    md.append(f"Context model fixed {len(fixed)} errors of the response-only model and introduced {len(broke)} new ones.\n")
    md.append("\n### Fixed by context\n" + examples(d, d.index.isin(fixed.index), "eval_sd", True, 5))
    md.append("\n\n### Broken by context\n" + examples(d, d.index.isin(broke.index), "eval_sd", True, 5))

    md.append("\n\n## Intended vs perceived\n")
    ct = pd.crosstab(d.label_intended.map({0: "speaker: not sarcastic", 1: "speaker: sarcastic"}),
                     d.label_perceived.map({0: "evaluators: not sarcastic", 1: "evaluators: sarcastic"}))
    md.append(ct.to_markdown())
    hidden = d[(d.label_intended == 1) & (d.label_perceived == 0)]
    md.append(f"\n\nOf the {len(hidden)} responses the speaker meant as sarcastic but evaluators did not, "
              f"the model called {100 * hidden.pred_ctx.mean():.0f}% sarcastic.\n")
    md.append("\n### Speaker meant sarcasm, evaluators missed it\n" +
              examples(d, (d.label_intended == 1) & (d.label_perceived == 0), "eval_mean", True, 5))

    md.append("\n\n## Per-speaker spread (test speakers)\n")
    spk = d.groupby("speaker_id").agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                      pct_sarcastic=("label_perceived", "mean"),
                                      pct_pred=("pred_ctx", "mean"))
    spk[["accuracy", "pct_sarcastic", "pct_pred"]] *= 100
    md.append(spk.round(1).sort_values("accuracy").to_markdown())
    corr = np.corrcoef(spk.pct_sarcastic, spk.pct_pred)[0, 1]
    md.append(f"\n\nCorrelation between a speaker's true sarcasm rate and the model's predicted rate: r = {corr:.2f}\n")

    (RES / "error_analysis.md").write_text("\n".join(md))
    d.to_csv(RES / "test_predictions_annotated.csv", index=False)
    print((RES / "error_analysis.md").read_text())


if __name__ == "__main__":
    main()

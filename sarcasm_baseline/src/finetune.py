"""Milestone 5: fine-tune a transformer that reads situation and response together.

Unlike the baseline (frozen BERT vector + logistic regression), every layer of
the model is updated, and the model reads the situation and the response as
one sequence ("<s> situation </s></s> response </s>"), so attention can relate
words in the response to the situation.

Model: distilroberta-base (82M parameters, a smaller version of RoBERTa). We
chose it over BERT-base because it trains about 3x faster on our CPU
(about 15 minutes per epoch) with similar accuracy on many tasks.

Training: binary cross-entropy on the perceived label, positive class
up-weighted by (#non-sarcastic / #sarcastic) to match the baseline's balanced
class weights; AdamW, learning rate 3e-5 with linear warm-up/decay, batch 16,
2 epochs as in Jang and Frassinelli (2024); we keep the epoch with the best
validation F1. One seed (42). Batches group responses of similar length
(shuffled in chunks) to cut padding and training time.

Usage:
  python src/finetune.py --split speaker     # same split as Milestone 4
  python src/finetune.py --split situation   # unseen situations

Output: results/finetune_<split>_test.csv (item_id, prob) and _log.csv
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

ROOT = Path(__file__).resolve().parents[1]
MODEL = "distilroberta-base"
SEED, BATCH, EPOCHS, LR, MAXLEN = 42, 16, 2, 3e-5, 160


def load(split):
    items = pd.read_csv(ROOT / "data" / "processed" / "csc_items.csv")
    if split == "situation":
        s = pd.read_csv(ROOT / "data" / "processed" / "situation_split.csv")
        items = items.drop(columns="split").merge(s.rename(columns={"split_sit": "split"}), on="item_id")
    return {k: items[items.split == k].reset_index(drop=True) for k in ["train", "val", "test"]}


def length_batches(df, rng, chunk=50):
    """Shuffle, then sort by length inside chunks of `chunk` batches, so each
    batch holds similar-length texts; batch order is shuffled again."""
    order = rng.permutation(len(df))
    length = (df.context_text.str.len() + df.response_text.str.len()).values
    batches = []
    for c in range(0, len(order), chunk * BATCH):
        part = order[c:c + chunk * BATCH]
        part = part[np.argsort(length[part], kind="stable")]
        batches += [part[i:i + BATCH] for i in range(0, len(part), BATCH)]
    return [batches[i] for i in rng.permutation(len(batches))]


@torch.no_grad()
def predict(model, tok, df):
    model.eval()
    out = []
    for i in range(0, len(df), 64):
        b = df.iloc[i:i + 64]
        enc = tok(b.context_text.tolist(), b.response_text.tolist(), padding=True,
                  truncation=True, max_length=MAXLEN, return_tensors="pt")
        out.append(torch.sigmoid(model(**enc).logits.squeeze(-1)).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["speaker", "situation"], default="speaker")
    args = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(2)
    data = load(args.split)
    tr = data["train"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1)
    y = tr.label_perceived.values
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y == 0).sum() / (y == 1).sum(), dtype=torch.float))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(tr) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best, log, rng = (-1, None, None), [], np.random.default_rng(SEED)
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); tot = 0
        for bi, idx in enumerate(length_batches(tr, rng)):
            b = tr.iloc[idx]
            enc = tok(b.context_text.tolist(), b.response_text.tolist(), padding=True,
                      truncation=True, max_length=MAXLEN, return_tensors="pt")
            loss = loss_fn(model(**enc).logits.squeeze(-1),
                           torch.tensor(b.label_perceived.values, dtype=torch.float))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); tot += loss.item()
            if bi % 50 == 0:
                print(f"epoch {ep} batch {bi} loss {tot / (bi + 1):.3f} {time.time() - t0:.0f}s", flush=True)
        pv = predict(model, tok, data["val"])
        f1 = f1_score(data["val"].label_perceived, pv >= 0.5)
        log.append({"epoch": ep, "train_loss": tot / (bi + 1), "val_f1": f1, "minutes": (time.time() - t0) / 60})
        print(log[-1], flush=True)
        if f1 > best[0]:
            best = (f1, ep, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    te = data["test"]
    pd.DataFrame({"item_id": te.item_id, "prob": predict(model, tok, te)}).to_csv(
        ROOT / "results" / f"finetune_{args.split}_test.csv", index=False)
    pd.DataFrame(log).assign(best_epoch=best[1]).to_csv(ROOT / "results" / f"finetune_{args.split}_log.csv", index=False)
    print("best epoch", best[1], "val F1", round(best[0], 3))


if __name__ == "__main__":
    main()

"""Step 2: encode every response with a frozen BERT model and cache the vectors.

BERT is used only as a feature extractor (no fine-tuning). Each text is passed
through bert-base-uncased and we keep the mean of the last-layer token vectors
(padding excluded), giving one 768-dimensional vector per item.

Two inputs are encoded:
  * response      - the response on its own
  * context_pair  - "[CLS] context [SEP] response [SEP]", so the vector can
                    reflect the situation the response was written for

Usage:  python src/embed.py            (about 5-10 minutes on a laptop CPU)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "processed" / "csc_items.csv"
OUT = ROOT / "embeddings"
MODEL = "bert-base-uncased"
BATCH = 32


@torch.no_grad()
def encode(texts, pairs=None, max_len=128):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    out = []
    for i in range(0, len(texts), BATCH):
        a = texts[i:i + BATCH]
        b = pairs[i:i + BATCH] if pairs is not None else None
        enc = tok(a, b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        hidden = model(**enc).last_hidden_state                # (batch, tokens, 768)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())  # mean pooling
        if (i // BATCH) % 20 == 0:
            print(f"  {i + len(a)}/{len(texts)}", flush=True)
    return np.vstack(out).astype(np.float32)


def main():
    torch.manual_seed(0)
    OUT.mkdir(exist_ok=True)
    items = pd.read_csv(ITEMS)
    print("Encoding responses ...")
    np.save(OUT / "bert_response.npy", encode(items.response_text.tolist()))
    print("Encoding context + response pairs ...")
    np.save(OUT / "bert_context_pair.npy",
            encode(items.context_text.tolist(), items.response_text.tolist(), max_len=192))
    print("Saved to", OUT)


if __name__ == "__main__":
    main()

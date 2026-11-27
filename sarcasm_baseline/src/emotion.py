"""Milestone 5: score every response for emotion (to test the instructor's idea
that the models react to strong emotion rather than sarcasm).

Classifier: j-hartmann/emotion-english-distilroberta-base (Hartmann 2022), which
gives probabilities for anger, disgust, fear, joy, neutral, sadness, surprise.
We use the response text only.

Derived scores:
  emotion_intensity = 1 - P(neutral)
  negative_emotion  = P(anger) + P(disgust)

Output: data/processed/emotion_scores.csv
Usage:  python src/emotion.py   (about 2-4 minutes on CPU)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "j-hartmann/emotion-english-distilroberta-base"


@torch.no_grad()
def main():
    items = pd.read_csv(ROOT / "data" / "processed" / "csc_items.csv")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    texts, out = items.response_text.tolist(), []
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=96, return_tensors="pt")
        out.append(torch.softmax(model(**enc).logits, -1).numpy())
    p = pd.DataFrame(np.vstack(out), columns=[f"emo_{l}" for l in labels])
    p.insert(0, "item_id", items.item_id)
    p["emotion_intensity"] = 1 - p.emo_neutral
    p["negative_emotion"] = p.emo_anger + p.emo_disgust
    p["top_emotion"] = p[[f"emo_{l}" for l in labels]].idxmax(1).str.replace("emo_", "")
    p.to_csv(ROOT / "data" / "processed" / "emotion_scores.csv", index=False)
    print(p.top_emotion.value_counts())


if __name__ == "__main__":
    main()

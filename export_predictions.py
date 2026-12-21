# export_predictions.py
# Turns the saved test-set logits (results/logits_*.npz) into one readable CSV:
# results/test_predictions.csv with one row per photo x model x seed.
#
#   python export_predictions.py

import csv
from pathlib import Path

import numpy as np

CLASSES = ["buildings", "forest", "glacier", "mountain", "water", "street"]
RESULTS = Path("results")

with open("test_set/photos.csv", newline="", encoding="utf-8") as f:
    photos = list(csv.DictReader(f))

rows = []
for file in sorted(RESULTS.glob("logits_*.npz")):
    _, model, seed = file.stem.split("_")
    logits = np.load(file)["test"]
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    for photo, p in zip(photos, probs):
        rows.append({
            "filename": photo["filename"],
            "true_class": photo["class"],
            "model": model,
            "seed": seed[1:],
            "predicted": CLASSES[p.argmax()],
            "confidence": round(float(p.max()), 4),
            **{f"p_{c}": round(float(v), 4) for c, v in zip(CLASSES, p)},
        })

with open(RESULTS / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to results/test_predictions.csv")

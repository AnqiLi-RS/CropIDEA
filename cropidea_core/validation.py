"""Evaluate both training stages at independent reference points."""

import csv
import json

from rasterio.windows import Window
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def validate(path, embedding, mapped, cold, names):
    truth, predictions, cold_predictions = [], [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            x, y, label = float(row["x"]), float(row["y"]), int(row["label"])
            r, c = mapped.index(x, y)
            if not (0 <= r < mapped.height and 0 <= c < mapped.width):
                continue
            window = Window(c, r, 1, 1)
            predicted = int(mapped.read(1, window=window)[0, 0])
            if predicted and 1 <= label <= len(names):
                vectors, _ = embedding.read_window(window)
                vector = vectors.reshape(1, -1) / 10000
                truth.append(label)
                predictions.append(predicted)
                cold_predictions.append(int(cold.predict(vector)[0]))
    if not truth:
        raise ValueError("No validation points intersect valid classified pixels.")
    for stage, labels in (("cold_start", cold_predictions), ("regional_adaptation", predictions)):
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, labels, labels=range(1, len(names) + 1), zero_division=0
        )
        print(json.dumps({"stage": stage, "OA": accuracy_score(truth, labels),
                          "mF1": f1.mean(), "classes": {
                              name: dict(precision=p, recall=r, f1=f, support=int(n))
                              for name, p, r, f, n in zip(names, precision, recall, f1, support)
                          }}))

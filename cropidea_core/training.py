"""Cold-start and regional adaptation random forests."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .pseudo_labels import pseudo_labels, uncertainty
from .sampling import kmeans_keep, select_low_entropy


def train(features, indices, budget, clean, seed, rice_column=None):
    labels, entropy = pseudo_labels(indices, rice_column)
    class_count = indices.shape[1] + 1
    selected = select_low_entropy(labels, entropy, np.full(class_count, 1 / class_count), budget)
    if clean:
        selected = selected[kmeans_keep(features[selected], labels[selected], class_count, seed)]
    cold = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    cold.fit(features[selected], labels[selected])
    refined = cold.predict(features)
    shares = np.bincount(refined, minlength=class_count + 1)[1:] / len(refined)
    extra = select_low_entropy(refined, uncertainty(cold.predict_proba(features)), shares, budget)
    # Keep the first-stage seeds and add only previously unused pixels.
    extra = extra[~np.isin(extra, selected)]
    final = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    final.fit(features[np.r_[selected, extra]], np.r_[labels[selected], refined[extra]])
    return cold, final

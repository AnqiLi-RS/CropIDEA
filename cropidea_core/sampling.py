"""Regional pixel sampling, confidence ranking and class safeguards."""

import numpy as np
from sklearn.cluster import KMeans

from .rasters import read_pixels, windows


def sample_rasters(embedding, indices, bands, mask_band, limit, seed):
    rng = np.random.default_rng(seed)
    keys = np.empty(0)
    features = np.empty((0, embedding.count), dtype=np.float32)
    scores = np.empty((0, len(bands)), dtype=np.float32)
    for window in windows(indices):
        layers, valid = read_pixels(indices, window, [*bands, mask_band])
        valid &= layers[..., -1] > 0
        if not valid.any():
            continue
        vectors, valid_embedding = embedding.read_window(window)
        valid &= valid_embedding
        priorities = rng.random(valid.sum())
        take = priorities < (keys.max() if len(keys) == limit else np.inf)
        keys = np.r_[keys, priorities[take]]
        features = np.vstack((features, vectors[valid][take]))
        scores = np.vstack((scores, layers[valid][take, :-1]))
        if len(keys) > limit:
            keep = np.argpartition(keys, limit - 1)[:limit]
            keys, features, scores = keys[keep], features[keep], scores[keep]
    if len(keys) < 2:
        raise ValueError("At least two valid cropland pixels are needed.")
    return features / 10000, scores


def kmeans_keep(features, labels, class_count, seed=2026):
    clusters = KMeans(min(class_count * 2, len(features)), n_init=10,
                      random_state=seed).fit_predict(features)
    groups = np.unique(clusters)
    keep = np.zeros(len(labels), dtype=bool)
    for group in groups:
        members = clusters == group
        counts = np.bincount(labels[members])
        if counts.max() / members.sum() >= 0.80:
            keep |= members & (labels == counts.argmax())
    # Keep each class in the cluster with its largest sample count.
    for label in np.unique(labels):
        members = labels == label
        best = max(groups, key=lambda group: np.count_nonzero(members & (clusters == group)))
        keep |= members & (clusters == best)
    return keep


def select_low_entropy(labels, entropy, proportions, budget):
    counts = np.maximum(1, np.floor(proportions * budget).astype(int))
    selected = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        order = np.argsort(entropy[members], kind="stable")
        selected.append(members[order[:counts[label - 1]]])
    return np.concatenate(selected)

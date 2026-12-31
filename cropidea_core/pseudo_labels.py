"""Crop evidence, mixture selection and pseudo-label entropy."""

import numpy as np
from scipy.special import xlogy
from scipy.stats import norm
from sklearn.mixture import GaussianMixture


def crop_posterior(values):
    """Select the mixture by ICL and score the highest-mean component."""
    matrix = values[:, None]
    maximum = min(5, np.unique(values).size)
    if maximum < 2:
        return np.zeros(len(values))
    candidates = []
    for count in range(2, maximum + 1):
        model = GaussianMixture(count, n_init=10, random_state=42).fit(matrix)
        probabilities = model.predict_proba(matrix)
        icl = model.bic(matrix) - 2 * xlogy(probabilities, probabilities).sum()
        candidates.append((icl, model, probabilities))
    _, model, probabilities = min(candidates, key=lambda item: item[0])
    means = model.means_.ravel()
    target = means.argmax()
    scores = probabilities[:, target]
    if np.any(np.diff(scores[np.argsort(values)]) < -1e-10):
        cumulative = norm.cdf(matrix, means, np.sqrt(model.covariances_.ravel()))
        foreground = cumulative[:, target] * model.weights_[target]
        background = (1 - cumulative) * model.weights_
        background[:, target] = 0
        scores = foreground / np.maximum(foreground + background.sum(axis=1), 1e-12)
    return scores


def pseudo_labels(indices, rice_column=None):
    probabilities = np.zeros(indices.shape, dtype=float)
    for column, values in enumerate(indices.T):
        if column == rice_column:
            probabilities[:, column] = values
        else:
            probabilities[:, column] = crop_posterior(values)
    other = np.maximum(1 - probabilities.sum(axis=1), 0)
    probabilities = np.column_stack((probabilities, other))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities.argmax(axis=1) + 1, uncertainty(probabilities)


def uncertainty(probabilities):
    return -xlogy(probabilities, probabilities).sum(axis=1)

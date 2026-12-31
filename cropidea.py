"""Train and apply CropIDEA on a pair of Earth Engine GeoTIFF exports."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.special import xlogy
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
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


def pseudo_labels(indices):
    probabilities = np.column_stack([crop_posterior(values) for values in indices.T])
    other = np.maximum(1 - probabilities.sum(axis=1), 0)
    probabilities = np.column_stack((probabilities, other))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities.argmax(axis=1) + 1, uncertainty(probabilities)


def uncertainty(probabilities):
    return -xlogy(probabilities, probabilities).sum(axis=1)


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
    return np.concatenate([
        members[np.argsort(entropy[members], kind="stable")[:counts[label - 1]]]
        for label in np.unique(labels) for members in [np.flatnonzero(labels == label)]
    ])


def train(features, indices, budget, clean, seed):
    labels, entropy = pseudo_labels(indices)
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


def windows(dataset, size=512):
    for row in range(0, dataset.height, size):
        for col in range(0, dataset.width, size):
            yield Window(col, row, min(size, dataset.width - col), min(size, dataset.height - row))


def read_pixels(dataset, window, bands=None):
    data = dataset.read(bands, window=window, masked=True, out_dtype="float32")
    valid = (~np.ma.getmaskarray(data) & np.isfinite(data.data)).all(axis=0)
    return np.moveaxis(data.data, 0, -1), valid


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
        vectors, valid_embedding = read_pixels(embedding, window)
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
    return features / 10000, scores / 10000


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
                vector = embedding.read(window=window).reshape(1, -1) / 10000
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding", type=Path)
    parser.add_argument("indices", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crop-names", nargs="+", default=["Maize", "Soybean", "Paddy"])
    parser.add_argument("--bands", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--mask-band", type=int, default=6)
    parser.add_argument("--pool", type=int, default=50000)
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--kmeans", action="store_true")
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    if len(args.bands) != len(args.crop_names) or not 1 <= len(args.bands) <= 253:
        parser.error("Provide one crop name per crop index band.")
    if not 2 <= args.pool or not 1 <= args.budget <= args.pool:
        parser.error("Use a pool of at least two pixels and a positive budget within the pool.")
    if args.output.exists():
        parser.error("The output path already exists.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    names = [*args.crop_names, "Other"]
    with rasterio.open(args.embedding) as embedding, rasterio.open(args.indices) as indices:
        if (embedding.crs, embedding.transform, embedding.shape) != (
                indices.crs, indices.transform, indices.shape):
            raise ValueError("Embedding and index rasters must share a CRS, transform and shape.")
        features, scores = sample_rasters(embedding, indices, args.bands, args.mask_band,
                                          args.pool, args.seed)
        cold, final = train(features, scores, args.budget, args.kmeans, args.seed)
        profile = embedding.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="uint8", nodata=0, compress="deflate",
                       tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        with rasterio.open(args.output, "w", **profile) as mapped:
            mapped.update_tags(classes="0=NoData," + ",".join(
                f"{code}={name}" for code, name in enumerate(names, start=1)))
            mapped.set_band_description(1, "CropIDEA crop classification")
            for window in windows(indices):
                layers, valid = read_pixels(indices, window, [*args.bands, args.mask_band])
                vectors, valid_embedding = read_pixels(embedding, window)
                valid &= valid_embedding & (layers[..., -1] > 0)
                result = np.zeros(valid.shape, dtype=np.uint8)
                if valid.any():
                    result[valid] = final.predict(vectors[valid] / 10000)
                mapped.write(result, 1, window=window)
        if args.validation:
            with rasterio.open(args.output) as mapped:
                validate(args.validation, embedding, mapped, cold, names)


if __name__ == "__main__":
    main()

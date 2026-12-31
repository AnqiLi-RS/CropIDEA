"""Run the regional mapping workflow for a single export or a tile directory."""

from contextlib import closing

import numpy as np
import rasterio

from .mapping import write_map
from .rasters import EmbeddingTiles
from .sampling import sample_rasters
from .training import train
from .validation import validate


def run(args):
    rice_column = args.crop_names.index("Paddy") if "Paddy" in args.crop_names else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    names = [*args.crop_names, "Other"]
    with rasterio.open(args.indices) as indices, closing(EmbeddingTiles(args.embedding, indices)) as embedding:
        features, scores = sample_rasters(embedding, indices, args.bands, args.mask_band,
                                          args.pool, args.seed)
        evidence = scores / 10000
        if rice_column is not None:
            rice = scores[:, rice_column]
            if not np.isin(rice, [0, 1]).all():
                raise ValueError("Paddy must contain 0 or 1. Re-export the index TIFF with GEE.txt.")
            evidence[:, rice_column] = rice
        cold, final = train(features, evidence, args.budget, args.kmeans, args.seed, rice_column)
        write_map(args.output, embedding, indices, args.bands, args.mask_band, final, names)
        if args.validation:
            with rasterio.open(args.output) as mapped:
                validate(args.validation, embedding, mapped, cold, names)

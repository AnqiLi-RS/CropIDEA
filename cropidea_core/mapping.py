"""Blockwise classification on the index raster grid."""

import numpy as np
import rasterio

from .rasters import read_pixels, windows


def write_map(output, embedding, indices, bands, mask_band, model, names):
    profile = indices.profile.copy()
    profile.update(driver="GTiff", count=1, dtype="uint8", nodata=0, compress="deflate",
                   tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    with rasterio.open(output, "w", **profile) as mapped:
        mapped.update_tags(classes="0=NoData," + ",".join(
            f"{code}={name}" for code, name in enumerate(names, start=1)))
        mapped.set_band_description(1, "CropIDEA crop classification")
        for window in windows(indices):
            layers, valid = read_pixels(indices, window, [*bands, mask_band])
            vectors, valid_embedding = embedding.read_window(window)
            valid &= valid_embedding & (layers[..., -1] > 0)
            result = np.zeros(valid.shape, dtype=np.uint8)
            if valid.any():
                result[valid] = model.predict(vectors[valid] / 10000)
            mapped.write(result, 1, window=window)

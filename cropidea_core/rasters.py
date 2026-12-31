"""Windowed raster access and aligned embedding tile reads."""

from collections import OrderedDict

import numpy as np
import rasterio
from rasterio.windows import Window


def windows(dataset, size=512):
    for row in range(0, dataset.height, size):
        for col in range(0, dataset.width, size):
            yield Window(col, row, min(size, dataset.width - col), min(size, dataset.height - row))


def read_pixels(dataset, window, bands=None):
    data = dataset.read(bands, window=window, masked=True, out_dtype="float32")
    valid = (~np.ma.getmaskarray(data) & np.isfinite(data.data)).all(axis=0)
    return np.moveaxis(data.data, 0, -1), valid


class EmbeddingTiles:
    """Read aligned embedding tiles in the pixel coordinates of the index raster."""

    def __init__(self, path, grid):
        paths = sorted(p for p in path.iterdir() if p.is_file() and
                       p.suffix.lower() in {".tif", ".tiff"}) if path.is_dir() else [path]
        if not paths:
            raise ValueError(f"No embedding GeoTIFFs found in {path}")
        self.tiles = []
        self.open_files = OrderedDict()
        for filename in paths:
            with rasterio.open(filename) as tile:
                if not self.tiles:
                    self.count = tile.count
                    schema = tile.dtypes, tile.descriptions
                if (tile.dtypes, tile.descriptions) != schema:
                    raise ValueError(f"Embedding band schema differs in {filename}")
                offset = ~grid.transform * tile.transform
                col, row = round(offset.c), round(offset.f)
                if (tile.crs != grid.crs or not np.allclose(
                        tuple(offset)[:6], (1, 0, col, 0, 1, row), atol=1e-6, rtol=0)):
                    raise ValueError(f"Embedding tile is off the index grid: {filename}")
                self.tiles.append((filename, Window(col, row, tile.width, tile.height)))

    def close(self):
        for dataset in self.open_files.values():
            dataset.close()

    def read_window(self, window):
        shape = (int(window.height), int(window.width))
        vectors = np.zeros((*shape, self.count), dtype=np.float32)
        valid = np.zeros(shape, dtype=bool)
        for path, bounds in self.tiles:
            if not rasterio.windows.intersect(bounds, window):
                continue
            overlap = bounds.intersection(window)
            source = Window(overlap.col_off - bounds.col_off, overlap.row_off - bounds.row_off,
                            overlap.width, overlap.height)
            destination = Window(overlap.col_off - window.col_off, overlap.row_off - window.row_off,
                                 overlap.width, overlap.height).toslices()
            if path not in self.open_files:
                if len(self.open_files) >= 16:
                    self.open_files.popitem(last=False)[1].close()
                self.open_files[path] = rasterio.open(path)
            self.open_files.move_to_end(path)
            data, available = read_pixels(self.open_files[path], source)
            take = available & ~valid[destination]
            vectors[destination][take] = data[take]
            valid[destination] |= available
        return vectors, valid

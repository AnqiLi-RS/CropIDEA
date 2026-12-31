"""Mosaic classified districts on one aligned grid using first-valid precedence."""

import argparse
from pathlib import Path

import rasterio
from rasterio.merge import merge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("tiles", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output path already exists.")
    tiles = sorted(args.tiles)
    with rasterio.open(tiles[0]) as source:
        crs, transform = source.crs, source.transform
        classes = source.tags().get("classes")
    for path in tiles:
        with rasterio.open(path) as source:
            origin = ~transform * (source.transform.c, source.transform.f)
            if (source.crs != crs or source.count != 1 or source.dtypes != ("uint8",)
                    or source.nodata != 0 or source.tags().get("classes") != classes
                    or (source.transform.a, source.transform.b, source.transform.d, source.transform.e)
                    != (transform.a, transform.b, transform.d, transform.e)
                    or any(abs(value - round(value)) > 1e-7 for value in origin)):
                raise ValueError(f"Incompatible classification tile: {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    merge(tiles, method="first", nodata=0, dst_path=args.output, mem_limit=64,
          dst_kwds={"compress": "deflate", "tiled": True, "blockxsize": 512,
                    "blockysize": 512, "BIGTIFF": "IF_SAFER"})
    with rasterio.open(args.output, "r+") as output:
        if classes:
            output.update_tags(classes=classes)
        output.set_band_description(1, "CropIDEA crop classification")


if __name__ == "__main__":
    main()

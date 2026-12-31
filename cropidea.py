"""Train and apply CropIDEA using Earth Engine GeoTIFF exports."""

import argparse
from pathlib import Path

from cropidea_core.pipeline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding", type=Path, help="Embedding GeoTIFF or directory of aligned tiles")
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
    if len(args.bands) != len(args.crop_names):
        parser.error("Provide one index band per crop.")
    if len(args.crop_names) > 253 or len(set(args.crop_names)) != len(args.crop_names):
        parser.error("Use at most 253 distinct crop names.")
    if not 2 <= args.pool or not 1 <= args.budget <= args.pool:
        parser.error("Use a pool of at least two pixels and a positive budget within the pool.")
    if args.output.exists():
        parser.error("The output path already exists.")
    run(args)


if __name__ == "__main__":
    main()

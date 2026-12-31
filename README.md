# CropIDEA

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

**Crop Index-Driven task-specific classifier training on Embedding ARD**

[Paper · Remote Sensing of Environment](https://doi.org/10.1016/j.rse.2026.115846) · [Quick start](#quick-start) · [Large-area example](#large-area-example) · [Heilongjiang maps](#heilongjiang-20222024)

We first provide a worked example for **Fujin (S1), Heilongjiang, China**, using 2024 imagery to map maize, soybean, paddy rice and other crops.

CropIDEA maps crop types without manually labeled training samples. Crop-sensitive spectral indices supply probabilistic pseudo-labels, while pretrained satellite embeddings provide the features for classification. Low-entropy pseudo-labels initialize a random forest. A second training stage uses class proportions and predictions from the initial classifier to adapt the model to the mapping region.

![CropIDEA workflow from Sentinel-2 indices and satellite embeddings to regional crop maps](docs/workflow.png)

*Workflow from Fig. 2 of Li et al. (2027).*

### Results reported in the paper

| Experiment | Reported result |
|---|---|
| Pseudo-label construction | +7.24 percentage points macro F1 and +5.22 points overall accuracy |
| Comparison with conventional unsupervised methods | Average gains of +9.15 points macro F1 and +5.40 points overall accuracy |
| Crop area estimation | R² = 0.99 and nRMSE = 9.32% |
| Large-area mapping | Overall accuracy from 79.41% to 99.41% |

The paper evaluates AlphaEarth, Tessera and Embedded Seamless Data. AlphaEarth achieved the highest mapping accuracy in most study areas. The runnable GEE example exports AlphaEarth embeddings.

## Repository layout

```text
.
├── GEE.txt                         Earth Engine Code Editor script
├── cropidea.py                     Command-line entry point
├── cropidea_core/
│   ├── __init__.py                 Package definition
│   ├── pipeline.py                 Regional workflow
│   ├── rasters.py                  Grid alignment and embedding tile reads
│   ├── sampling.py                 Pixel sampling, entropy ranking and K-means safeguards
│   ├── pseudo_labels.py            GMM evidence, binary rice scores and normalization
│   ├── training.py                 Cold-start and regional random forests
│   ├── mapping.py                  Blockwise GeoTIFF prediction
│   └── validation.py               Independent reference point evaluation
├── requirements.txt                Python dependencies
├── docs/
│   ├── workflow.png                Paper Fig. 2
│   └── crop-map-comparison.png     Paper Fig. 4
├── examples/
│   └── mosaic.py                   Blockwise mosaicking of classified districts
└── HLJ_CropIDEA_2022_2024/
    ├── HLJ_2022_crop_classification_10m.tif
    ├── HLJ_2023_crop_classification_10m.tif
    └── HLJ_2024_crop_classification_10m.tif
```

## Quick start

1. Paste [GEE.txt](GEE.txt) into the [Earth Engine Code Editor](https://code.earthengine.google.com/). Import a district boundary FeatureCollection as `table`, then set `year` and `region`. The cropland mask uses ESRI, ESA WorldCover and a year-specific CLCD asset. Set the CLCD asset path to a readable asset with the same class scheme if necessary.
2. Run both Drive tasks. Download all embedding tiles for Fujin in 2024 into `inputs/embedding/`. Keep the index GeoTIFF alongside that folder. If the index export is split, mosaic its parts on the original grid first.
3. Install the dependencies with Python 3.10+ and run the classifier from the repository root.

### Fujin input layout

```text
.
├── cropidea.py
├── inputs/
│   ├── embedding/
│   │   ├── Fujin_GSE_2024-0000000000-0000000000.tif
│   │   ├── Fujin_GSE_2024-0000000000-0000016384.tif
│   │   └── ...
│   └── Fujin_Index.tif
└── outputs/
    └── Fujin_2024.tif              Created by the classifier
```

```bash
python -m pip install -r requirements.txt
python cropidea.py inputs/embedding inputs/Fujin_Index.tif outputs/Fujin_2024.tif
```

The first argument also accepts a single GeoTIFF. For tiled input, keep only embedding files from one export in the folder. The script reads every top-level `.tif` and `.tiff` file by geographic position. All tiles must share the index raster's CRS, resolution and pixel alignment, with the same embedding bands in the same order.

CropIDEA samples across the full region, constructs pseudo-labels jointly and trains one pair of random forests for Fujin. It reads the tiles in 512 × 512 windows and writes one classification GeoTIFF on the index raster's grid. Overlapping pixels use the first valid embedding in filename order. Uncovered pixels receive NoData (0).

Embedding values are scaled by 10,000. The Fujin index GeoTIFF contains six bands.

| Band | Layer | Stored values |
|---|---|---|
| 1 | Maize (NDCI) | Index × 10,000 |
| 2 | Soybean (GWCCI) | Index × 10,000 |
| 3 | Paddy | 0 or 1 |
| 4–5 | CIEX and CIEY | Individually masked temporal maxima × 10,000 |
| 6 | Cropland | 0 or 1 |

During the Fujin transplanting window (April 1 through May 31), Earth Engine tests each composite for **0.235 ≤ CIEX ≤ 0.346** and **0.300 ≤ CIEY ≤ 0.500**. Paddy is 1 if both conditions hold on at least one common date and 0 otherwise.

Python fits Gaussian mixtures with 2–5 components to the maize and soybean indices and selects each model by ICL. It takes the binary Paddy score directly from band 3. The residual score for Other is the positive part of one minus the sum of the three crop scores. All four scores are normalized together before assigning pseudo-labels and computing entropy. Output codes are 0 for NoData, 1 for maize, 2 for soybean, 3 for paddy rice and 4 for other crops.

Add `--kmeans` to enable sample cleaning. A cluster ordinarily needs at least 80% purity and agreement with the pseudo-label. The state-mapping safeguard keeps each observed class's samples in the cluster containing the largest number of samples from that class, regardless of that cluster's majority label. This protects classes already present in the training candidates. The per-region example does not implement donor-county sample replacement.

For optional independent evaluation, add `--validation inputs/reference.csv`. The local CSV takes `x,y,label` columns in the raster CRS and the output class codes. The script prints OA, macro F1 and class metrics for both random forests as proportions on the valid reference intersections. The Earth Engine script exports images only.

## Crop mapping results

![CropIDEA maps and detailed comparisons with baseline methods across six study areas](docs/crop-map-comparison.png)

*Fig. 4 from Li et al. (2027). The left panels show the full crop maps. The red boxes mark the areas compared at higher magnification on the right.*

## Large-area example

Export district pairs with a common projected CRS and a common pixel grid across the districts. Train one model per district with the same class order, then combine the resulting maps. The mosaic preserves the first valid pixel in filename order where districts overlap.

```bash
python cropidea.py inputs/district_a_GSE_2024.tif inputs/district_a_Index.tif outputs/district_a.tif --kmeans
python cropidea.py inputs/district_b_GSE_2024.tif inputs/district_b_Index.tif outputs/district_b.tif --kmeans
python examples/mosaic.py outputs/province_2024.tif outputs/district_a.tif outputs/district_b.tif
```

### Heilongjiang 2022–2024

The [Heilongjiang directory](HLJ_CropIDEA_2022_2024/) contains three archived 10 m classification GeoTIFFs. In each map, codes 1–4 denote maize, soybean, rice and other crops, respectively, and 0 is NoData. Use the CRS and geographic extent embedded in each TIFF. These published outputs can be opened directly in a GIS. Git LFS stores the GeoTIFFs when the repository is pushed. Run `git lfs pull` after cloning if the local files are LFS pointers.

## Citation

Li, A., Tang, K., Liu, T., Li, Z., Dou, Y., Chen, X., & Chen, J. (2027). CropIDEA: Bridging the gap between embedding-based datasets and multi-class crop mapping via crop spectral indices. *Remote Sensing of Environment*, 350, 115846. [doi:10.1016/j.rse.2026.115846](https://doi.org/10.1016/j.rse.2026.115846)

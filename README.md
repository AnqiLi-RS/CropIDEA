# CropIDEA

**Crop Index-Driven task-specific classifier training on Embedding ARD**

[Paper · Remote Sensing of Environment](https://doi.org/10.1016/j.rse.2026.115846) · [Quick start](#quick-start) · [Large-area example](#large-area-example) · [Heilongjiang maps](#heilongjiang-20222024)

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
├── cropidea.py                     Local training, prediction and optional validation
├── requirements.txt                Python dependencies
├── docs/
│   ├── workflow.png                Paper Fig. 2
│   └── large-area-mapping.png      Paper Fig. 9
├── examples/
│   └── mosaic.py                   Blockwise mosaicking of classified districts
└── HLJ_CropIDEA_2022_2024/
    ├── HLJ_2022_crop_classification_10m.tif
    ├── HLJ_2023_crop_classification_10m.tif
    └── HLJ_2024_crop_classification_10m.tif
```

## Quick start

1. Paste [GEE.txt](GEE.txt) into the [Earth Engine Code Editor](https://code.earthengine.google.com/). Import a district boundary FeatureCollection as `table`, then set `year` and `region`. The cropland mask uses ESRI, ESA WorldCover and a year-specific CLCD asset. Set the CLCD asset path to a readable asset with the same class scheme if necessary.
2. Run the two Drive tasks and download the matching embedding and index GeoTIFFs. If Drive splits an export, assemble its pieces on the original grid before running the local script.
3. Install Python 3.10+ dependencies and run the classifier from the repository root.

```bash
python -m pip install -r requirements.txt
python cropidea.py inputs/Fujin_GSE_2024.tif inputs/Fujin_Index.tif outputs/Fujin_2024.tif
```

The inputs must have the same CRS, affine transform and raster dimensions. Both exports store values scaled by 10,000. The index export bands are **Maize (NDCI), Soybean (GWCCI), Paddy (transplanting-window median CIEY), CIEX, CIEY, and cropland mask**, in that order. Set `--bands`, `--crop-names` and `--mask-band` to use a different export schema. The default classification codes are `0` NoData, `1` Maize, `2` Soybean, `3` Paddy and `4` Other crops.

The local example fits 2–5 Gaussian components per crop index and selects the mixture by ICL. It uses the highest-mean component for crop evidence with a CDF fallback for non-monotonic PDF posteriors. In this threshold-free version, rice uses **continuous CIEY** as its input to the same procedure. This changes the historical rice decision rule. The paper's accuracy values and archived maps describe the published experiments. This portable example fits within each export region and estimates adaptation proportions from a bounded pixel pool.

Add `--kmeans` to enable sample cleaning. A cluster ordinarily needs at least 80% purity and agreement with the pseudo-label. The state-mapping safeguard keeps each observed class's samples in the cluster containing the largest number of samples from that class, regardless of that cluster's majority label. This protects classes already present in the training candidates. The per-region example does not implement donor-county sample replacement.

For optional independent evaluation, add `--validation inputs/reference.csv`. The local CSV takes `x,y,label` columns in the raster CRS and the output class codes. The script prints OA, macro F1 and class metrics for both random forests as proportions on the valid reference intersections. The Earth Engine script exports images only.

## Large-area example

![Examples of large-area crop mapping and comparison with survey records](docs/large-area-mapping.png)

*Large-area experiment from Fig. 9 of Li et al. (2027).*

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

The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind. The workflow and regional map panels are reproduced from the paper.

# 4D-OBC SOM grouping

Code for the grouping of 4D Objects-by-Change (4D-OBCs, Anders et al., 2021) detected in permanent terrestrial laser scanning (PLS) time series using Self-Organizing Maps (SOMs) and hierarchical agglomerative clustering. 

The pipeline takes `py4dgeo` spatiotemporal analysis objects as input (Höfle et al., 2026; [https://github.com/3dgeo-heidelberg/py4dgeo](https://github.com/3dgeo-heidelberg/py4dgeo)), extracts a set of temporal and spatial features per change object, trains separate SOMs for erosion and deposition, clusters the SOM nodes, and produces figures linking cluster activity to environmental drivers (given a pandas DataFrame of environmental drivers).

---

## Repository structure

```
.
├── combine_subsets.py          # Step 1 – feature extraction and export
├── grouping.py                 # Step 2 – filtering, SOM training, clustering
├── plot_active_count_drivers.py # Step 3 – visualisation of cluster activity vs drivers
└── README.md
```

---

## Pipeline overview

### Step 1 — `combine_subsets.py`

Reads all py4dgeo `SpatiotemporalAnalysis` archives (`.zip`) from an input directory (cf. [py4dgeo example](https://nbviewer.org/github/3dgeo-heidelberg/py4dgeo/blob/24fe2b105c1f05bc30dab02b16960ba09c3b0f0b/demo/4dobc-change_analysis.ipynb) for how to obtain these). For each detected change object it computes a comprehensive set of temporal features (sign, area-under-curve, peak change, slope, acceleration — for both the seed corepoint time series and the spatially integrated volume time series) as well as spatial features (area, location, duration). All objects across subsets are concatenated into a single `df_objects.pkl` DataFrame. The raw distance arrays, corepoints, and timestamps of each subset are also exported as NumPy arrays for downstream use.

### Step 2 — `grouping.py`

Loads the feature DataFrame and applies a sequence of preprocessing steps before training the SOMs:

1. **Heterogeneity filtering** — objects where a non-trivial fraction of corepoints have the opposite sign to the dominant change direction are removed.
2. **Deep intertidal filtering** — objects with unrealistically large amplitudes far from the berm are removed as likely instrument artefacts.
3. **Overlap merging** — spatially and temporally overlapping objects (identified via pairwise IoU scores, following Ulm et al., 2025) are merged into a single representative object.
4. **Resampling and scaling** — variable-length time series are resampled to a fixed length; scalar and time series features are independently min–max scaled.
5. **SOM training** — separate SOMs are trained for erosion and deposition objects, optionally using Maximum Dissimilarity Analysis (MDA) to order training samples.
6. **Hierarchical clustering** — SOM node mean feature vectors are clustered using agglomerative clustering (Manhattan distance, average linkage). Silhouette scores over a range of thresholds guide threshold selection.

Outputs are saved to a timestamped run directory and include the clustered `df_objects_grouped.pkl`, SOM quality scores, feature heat maps, dendrograms, PCA projections, and hexagonal SOM grid plots.

### Step 3 — `plot_active_count_drivers.py`

Loads the clustered DataFrame and an hourly environmental driver DataFrame. For a user-specified time window and set of clusters it produces a multi-panel figure with 24-hour rolling-mean environmental drivers (wind direction, wind speed, significant wave height, peak wave period, water level) in the upper panels and the number of simultaneously active objects per selected cluster in the lower panels.

---

## Installation

Python 3.9 or higher is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

A minimal `requirements.txt`:

```
numpy
pandas
matplotlib
scipy
scikit-learn
tslearn
minisom
py4dgeo
```

---

## Usage

### Step 1 — Extract features from py4dgeo archives

```bash
python combine_subsets.py \
    --input /path/to/subset_zips/ \
    --output /path/to/output_dir/
```

**Output files written to `--output`:**

| File | Description |
|---|---|
| `df_objects.pkl` | Combined feature DataFrame (one row per 4D-OBC) |
| `<subset>_distances.npy` | Smoothed distance array per subset (float16) |
| `<subset>_corepoints.npy` | Corepoint XYZ coordinates per subset (float16) |
| `<subset>_timestamps.npy` | Absolute epoch timestamps per subset |

---

### Step 2 — Train SOM and cluster objects

```bash
python grouping.py \
    --input_dir /path/to/output_dir/ \
    --output_dir /path/to/som_runs/ \
    --rsize 273 \
    --ts_feature volume_ts_resampled \
    --features seed_sign ts_feature area duration seed_maxAbsChange seed_maxSlope seed_minSlope seedLocY end_volume \
    --rows 8 \
    --cols 8 \
    --sigma 4 \
    --topology hexagonal \
    --mda 1
    --deposition_cluster_threshold 0.3
    --erosion_cluster_threshold 0.26
```

| Argument | Description |
|---|---|
| `--input_dir` | Directory containing `df_objects.pkl` and per-subset `.npy` arrays |
| `--output_dir` | Root directory for SOM run outputs (a timestamped subdirectory is created per run) |
| `--rsize` | Number of time steps to resample each time series to |
| `--ts_feature` | Column name of the time series feature to use (`seed_centered_resampled` or `volume_ts_resampled`) |
| `--features` | Space-separated list of feature columns to include in the SOM input vector (must include `seed_sign` and `ts_feature`) |
| `--rows` / `--cols` | SOM grid dimensions |
| `--sigma` | SOM neighbourhood radius |
| `--topology` | SOM topology: `rectangular` or `hexagonal` |
| `--mda` | `1` to use Maximum Dissimilarity Analysis ordering, `0` for random ordering |
| `--deposition_cluster_threshold` | Hierarchical clustering threshold for the deposition 4D-OBCs |
| `--erosion_cluster_threshold` |  Hierarchical clustering threshold for the erosion 4D-OBCs |

**Output files written to `<output_dir>/<timestamp>/`:**

| File | Description |
|---|---|
| `<timestamp>.json` | Full parameter record for reproducibility |
| `df_objects_grouped.pkl` | DataFrame with SOM node and cluster assignments added |
| `scores.txt` | SOM topographic and quantization errors |
| `silhouette_scores.png` | Silhouette score vs distance threshold plot |
| `erosion_clusters_<t>.png` | Cluster assignment grid for erosion SOM |
| `deposition_clusters_<t>.png` | Cluster assignment grid for deposition SOM |
| `erosion_dendrogram_<t>.png` | Colour-coded dendrogram for erosion clusters |
| `deposition_dendrogram_<t>.png` | Colour-coded dendrogram for deposition clusters |
| `erosion_pca_allsamples_meanfeats_<t>.png` | PCA projection of erosion objects and SOM nodes |
| `deposition_pca_allsamples_meanfeats_<t>.png` | PCA projection of deposition objects and SOM nodes |
| `*_ts.png` | Hexagonal SOM grid with mean time series per node |
| `ranked_indices_*.npy` | Cached MDA sample ranking (reused across runs) |
| `df_temporal_iou_objects.pkl` | Pairwise temporal IoU matrix |
| `df_spatial_iou_objects.pkl` | Pairwise spatial IoU matrix |
---

### Step 3 — Visualise cluster activity vs environmental drivers

Edit the configuration block at the top of `plot_active_count_drivers.py` to point to your run directory and environmental driver file, then run:

```bash
python plot_active_count_drivers.py
```

The `selected_deposition_clusters` and `selected_erosion_clusters` lists and the `start` / `stop` date strings can be adjusted directly in the script to change which clusters and time window are displayed.

---

## Data requirements

| File | Description |
|---|---|
| `*.zip` (py4dgeo archives) | One archive per temporal subset, produced by py4dgeo's `SpatiotemporalAnalysis` |
| `df_environment.pkl` | Hourly environmental driver DataFrame indexed by datetime to time stamps of PLS acquisitions, with columns: `DD` (wind direction, °), `FH` (wind speed, tenths of m/s), `WH` (water level, cm), `h_1_3_td` (significant wave height, cm), `t_h_1_3` (peak wave period, s) |

---

## Notes

- **Cell size assumption**: area and volume features assume a corepoint grid spacing of 1 m, so each corepoint represents 1 m². If a different spacing is used, `area` and `volume` outputs must be scaled accordingly.
- **MDA caching**: computing the Maximum Dissimilarity Analysis ranking is expensive (O(n²)). The ranked index arrays are cached as `.npy` files in the run directory and reloaded automatically on subsequent calls to `grouping.py` with the same run directory.
- **IoU caching**: the pairwise spatial and temporal IoU matrices are similarly cached as `.pkl` files in the working directory and reloaded on subsequent runs.
- **Memory**: distance arrays are stored as `float16` to reduce memory use. For large datasets this may introduce minor numerical differences relative to `float32` computations.

---

## Citation

If you use this code, please cite:

Hulskemper, Daan Cornelis, José A. Á. Antolínez, Roderik Lindenbergh, and Katharina Anders. “Coastal Process Understanding through Automated Identification of Recurring Surface Dynamics in Permanent Laser Scanning Data of a Sandy Beach.” Preprint, Cross-cutting themes: Digital Landscapes: Insights into geomorphological processes from high-resolution topography and quantitative interrogation of topographic data, November 6, 2025. https://doi.org/10.5194/egusphere-2025-4964.

And:

Höfle, B., Kempf, D., Anders, K., Tabernig, R., Isensee, T., Huang, X., & Weiser, H. (2026). py4dgeo: library for change analysis in 4D point clouds. (Version 1.1.0) [Computer software]. https://github.com/3dgeo-heidelberg/py4dgeo

## References

Anders, Katharina, Lukas Winiwarter, Hubert Mara, Roderik Lindenbergh, Sander E. Vos, and Bernhard Höfle. “Fully Automatic Spatiotemporal Segmentation of 3D LiDAR Time Series for the Extraction of Natural Surface Changes.” ISPRS Journal of Photogrammetry and Remote Sensing 173 (March 2021): 297–308. https://doi.org/10.1016/j.isprsjprs.2021.01.015.

Höfle, B., Kempf, D., Anders, K., Tabernig, R., Isensee, T., Huang, X., & Weiser, H. (2026). py4dgeo: library for change analysis in 4D point clouds. (Version 1.1.0) [Computer software]. https://github.com/3dgeo-heidelberg/py4dgeo

Ulm, Maximilian, Melanie Elias, Anette Eltner, Eliisa Lotsari, and Katharina Anders. Automated Change Detection in Photogrammetric 4D Point Clouds – Transferability and Extension of 4D Objects-by-Change for Monitoring Riverbank Dynamics Using Low-Cost Cameras. 2025.

---

## Author

D.C. Hulskemper — [d.c.hulskemper@tudelft.nl](mailto:d.c.hulskemper@tudelft.nl)  
Delft University of Technology

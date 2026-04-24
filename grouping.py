#!/usr/bin/env python
# coding: utf-8
"""
Compute Self-Organising Maps (SOMs) of 4D Objects-by-Change (4D-OBCs).

This script loads a pre-computed 4D-OBC feature DataFrame (produced by
`combine_subsets.py`), applies a sequence of filtering and merging steps,
trains separate SOMs for erosion and deposition objects, and then performs
hierarchical agglomerative clustering on the SOM nodes. All intermediate
and final results are persisted to a timestamped run directory.

Pipeline overview:
  1. Load the 4D-OBC feature DataFrame and associated distance/corepoint/
     timestamp arrays.
  2. Filter heterogeneous objects (mixed erosion/deposition within one OBC).
  3. Filter physically implausible deep intertidal objects.
  4. Merge spatially and temporally overlapping objects (Ulm et al., 2025).
  5. Resample and scale time series and scalar features.
  6. Optionally rank training samples by Maximum Dissimilarity Analysis (MDA).
  7. Train SOMs independently for erosion and deposition objects.
  8. Perform hierarchical agglomerative clustering of SOM nodes at two
     distance thresholds (fine / coarse).
  9. Save cluster labels back to the DataFrame and export all figures.

Usage:
    python grouping.py \\
        --input_dir '.'\\
        --output_dir 'test_runs_som'\\
        --rsize 250 \\
        --ts_feature volume_ts_resampled \\
        --features seed_sign ts_feature area duration seed_maxAbsChange seed_maxSlope seed_minSlope seedLocY end_volume \\
        --rows 8 --cols 8 \\
        --sigma 4 \\
        --topology hexagonal \\
        --mda 1\\
        --deposition_cluster_threshold 0.3\\
        --erosion_cluster_threshold 0.26\\
author: d.c.hulskemper@tudelft.nl
"""

import math
import json
import os
import re
from datetime import datetime
from glob import glob
from pathlib import Path
import string


import matplotlib as mpl
mpl.use('Agg')  # Use non-interactive backend for server-side rendering
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.cm import hsv
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.transforms import blended_transform_factory
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as patches
from matplotlib.ticker import MaxNLocator

import numpy as np
import pandas as pd
from minisom import MiniSom
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from tslearn.preprocessing import TimeSeriesResampler
import argparse

from scipy.cluster.hierarchy import dendrogram, linkage

plt.style.use('seaborn-v0_8-darkgrid')

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Compute a hierarchically clustered SOM for a set of 4D-OBCs.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument('--input_dir',  help='Input directory containing df_objects.pkl and per-subset .npy arrays.', nargs='?', type=str, default='.')
parser.add_argument('--output_dir', help='Root output directory for all SOM runs.', nargs='?', type=str, default='test_runs_som')
parser.add_argument('--rsize',     help='Resample size of the time series feature.',  nargs='?', type=int)
parser.add_argument('--ts_feature',help='Time series feature column to use (e.g. seed_centered_resampled or volume_ts_resampled).', nargs='?', type=str)
parser.add_argument('--features',  help='Scalar feature columns to include in the SOM input vector.', nargs='+', required=True)
parser.add_argument('--rows',      help='Number of SOM rows.',    nargs='?', type=int)
parser.add_argument('--cols',      help='Number of SOM columns.', nargs='?', type=int)
parser.add_argument('--sigma',     help='SOM neighbourhood radius (sigma).', nargs='?', type=int)
parser.add_argument('--topology',  help='SOM topology (rectangular or hexagonal).', nargs='?', type=str)
parser.add_argument('--mda',       help='Use Maximum Dissimilarity Analysis (MDA) to order training samples (1 = yes).', nargs='?', type=int)
parser.add_argument('--deposition_cluster_threshold',       help='hierarchical clustering threshold for the deposition 4D-OBCs', nargs='?', type=float)
parser.add_argument('--erosion_cluster_threshold',       help='hierarchical clustering threshold for the erosion 4D-OBCs', nargs='?', type=float)

args = parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

# Input directory containing df_objects.pkl and per-subset .npy arrays
directory = args.input_dir

# Output root for all SOM run directories
som_directory = args.output_dir
if not os.path.exists(som_directory):
    os.makedirs(som_directory)

# Load the combined original feature DataFrame produced by combine_subsets.py
df_objects = pd.read_pickle(os.path.join(directory, 'df_objects.pkl'))
df_objects.reset_index(inplace=True)

# Reduce subset_id to an integer suffix extracted from the file stem
df_objects['subset_id'] = df_objects['subset_id'].map(lambda x: int(Path(x).stem[-1:]))

# Load per-subset distance, corepoint, and timestamp arrays into dicts keyed
# by integer subset_id.
dist_files = sorted(glob(directory + '*_distances.npy'))
core_files = sorted(glob(directory + '*_corepoints.npy'))
ts_files   = sorted(glob(directory + '*_timestamps.npy'))
print(dist_files)

dists = {}
cores = {}
times = {}
for distances_file, corepoints_file, timestamps_file in zip(dist_files, core_files, ts_files):
    subset_id  = int(Path(distances_file).stem[6:7])
    dists[subset_id] = np.load(distances_file,  allow_pickle=True).astype(np.float16)
    cores[subset_id] = np.load(corepoints_file, allow_pickle=True).astype(np.float16)
    times[subset_id] = np.load(timestamps_file, allow_pickle=True)


# ---------------------------------------------------------------------------
# Step 1: Filter heterogeneous objects
# ---------------------------------------------------------------------------
# An OBC is considered heterogeneous if a non-trivial fraction of its
# corepoints have the opposite sign to the dominant change direction. The
# minimum signed-fraction (min_sign_factor) quantifies this: a value of 0
# means all corepoints agree in sign; 0.5 means an equal split.

mins = []
for i, object_oi in df_objects.iterrows():
    idxs             = object_oi.indices
    start            = object_oi.start
    end              = object_oi.end
    object_subset_id = int(object_oi.subset_id)

    # Center each corepoint's distance time series at the first epoch
    dists_subset          = dists[object_subset_id][idxs, start:end + 1]
    dists_subset_centered = dists_subset - dists_subset[:, 0, None]

    # Determine per-corepoint sign from the integrated (summed) change
    sums  = np.sum(dists_subset_centered, axis=1)
    signs = sums / np.abs(sums)

    # Fraction of corepoints belonging to the minority sign
    positive_percentage = np.sum(signs < 0) / len(signs)
    negative_percentage = np.sum(signs > 0) / len(signs)
    mins.append(np.min([positive_percentage, negative_percentage]))

df_objects['min_sign_factor'] = mins

# Retain only objects where the minority-sign fraction is at or below threshold
t = 0.1
df_objects = df_objects[df_objects['min_sign_factor'] <= t]
df_objects.reset_index(inplace=True, drop=True)
df_objects['original_object_idx'] = df_objects.index


# ---------------------------------------------------------------------------
# Step 2: Filter implausible deep intertidal objects
# ---------------------------------------------------------------------------
# Objects located far from the berm (seedLocY < -250 m) and exhibiting
# unrealistically large change amplitudes (> 1 m) are removed. These are
# likely artefacts from the deep intertidal zone where instrument noise
# can exceed typical morphological signal magnitudes.

mins_ts = []
maxs_ts = []
for i, object in df_objects.iterrows():
    mins_ts.append(np.nanmin(object.seed_centered))
    maxs_ts.append(np.nanmax(object.seed_centered))

selected_idxs = ~(
    (df_objects.seedLocY < -250) &
    (
        ((np.array(mins_ts) < -1.0) & (df_objects.seed_sign == -1)) |
        ((np.array(maxs_ts) >  1.0) & (df_objects.seed_sign ==  1))
    )
)
df_objects = df_objects.loc[selected_idxs]
df_objects['original_object_idx'] = df_objects.index


# ---------------------------------------------------------------------------
# Step 3: Merge overlapping objects (Ulm et al., 2025)
# ---------------------------------------------------------------------------
# Pre-computed pairwise Intersection-over-Union (IoU) scores are used to
# identify groups of objects that overlap both spatially and temporally.
# Connected components of the overlap graph are found via DFS, and all
# objects in a component are merged into the one with the longest duration.

# if the IoU matrices have already been computed and cached, load them; otherwise compute and cache them for future runs
if os.path.isfile('df_temporal_iou_objects.pkl') and os.path.isfile('df_spatial_iou_objects.pkl'):
    df_temporal_iou = pd.read_pickle('df_temporal_iou_objects.pkl')
    df_spatial_iou  = pd.read_pickle('df_spatial_iou_objects.pkl')
else:
    # compute spatial and temporal IoU
    df_spatial_iou = pd.DataFrame(columns=df_objects.index, index = df_objects.index)
    df_temporal_iou = pd.DataFrame(columns=df_objects.index, index = df_objects.index)

    for i, object_i in df_objects.iterrows():
        if (i % 100) == 0:
            print(i)
        indices_i = object_i.indices
        epochs_i = np.arange(object_i.start, object_i.end + 1)
        sign_i = object_i.seed_sign
        subset_i = object_i.subset_id
        for j, object_j in df_objects.iterrows():
            sign_j = object_j.seed_sign
            subset_j = object_j.subset_id

            if (i == j) or (sign_i != sign_j) or (subset_i != subset_j):
                df_spatial_iou.loc[i,j] = np.nan
                df_temporal_iou.loc[i,j] = np.nan
                continue
            epochs_j = np.arange(object_j.start, object_j.end + 1)
            indices_j = object_j.indices

            df_temporal_iou.loc[i,j] = len(np.intersect1d(epochs_i, epochs_j)) / len(epochs_i)
            df_spatial_iou.loc[i,j] = len(np.intersect1d(indices_i, indices_j)) / len(indices_i)

        # save!
    df_temporal_iou.to_pickle('df_temporal_iou_objects.pkl')
    df_spatial_iou.to_pickle('df_spatial_iou_objects.pkl')

def find_connected_components(adjacency_matrix):
    """
    Find connected components of an undirected graph encoded as a 2D boolean
    array using depth-first search.

    Parameters
    ----------
    adjacency_matrix : array-like of shape (n, n)
        Binary adjacency matrix where a value of 1 indicates an edge.

    Returns
    -------
    components : list of list of int
        Each inner list contains the node indices belonging to one component.
    """
    n = len(adjacency_matrix)
    visited = [False] * n
    components = []

    def dfs(node, component):
        visited[node] = True
        component.append(node)
        for neighbor in range(n):
            if adjacency_matrix[node][neighbor] == 1 and not visited[neighbor]:
                dfs(neighbor, component)

    for node in range(n):
        if not visited[node]:
            component = []
            dfs(node, component)
            components.append(component)

    return components


# Apply IoU thresholds to build the overlap adjacency matrix
t_t = 0.9   # minimum temporal IoU to consider two objects overlapping
t_s = 0.4   # minimum spatial  IoU to consider two objects overlapping
indices_overlap = (df_temporal_iou > t_t) & (df_spatial_iou > t_s)
components = find_connected_components(indices_overlap.values)

# Map component positional indices back to the original DataFrame indices
idxs_df = []
for component in components:
    idxs_df.append([df_temporal_iou.index[idx] for idx in component])

# Merge components: keep the longest-duration object, update its attributes,
# and drop the shorter objects that are now subsumed.
_df_objects = df_objects.copy()

for component_idxs in idxs_df:
    if len(component_idxs) < 2:
        # Single-object component: copy row unchanged
        idx = component_idxs[0]
        _df_objects.loc[idx, :] = df_objects.loc[idx, :]
    else:
        objects_oi  = df_objects.loc[component_idxs]
        start       = objects_oi.start.min()
        end         = objects_oi.end.max()
        indices     = list(set(np.concatenate(objects_oi.indices.values)))
        longest_idx = objects_oi.duration.argmax()
        subset_id   = objects_oi.iloc[longest_idx].subset_id
        seed_index  = objects_oi.iloc[longest_idx].seed_idx

        # Update temporal extent and spatial footprint of the representative object
        _df_objects.loc[objects_oi.index[longest_idx], 'subset_id'] = subset_id
        _df_objects.at[objects_oi.index[longest_idx],  'indices']   = indices
        _df_objects.loc[objects_oi.index[longest_idx], 'start']     = start
        _df_objects.loc[objects_oi.index[longest_idx], 'end']       = end

        # Recompute the volume time series for the merged object footprint
        distances = dists[subset_id]
        tss       = distances[indices, start:end] - distances[indices, start, None]
        volume_ts = pd.Series(np.nansum(tss, axis=0))
        _df_objects.at[objects_oi.index[longest_idx], 'volume_ts']   = volume_ts
        _df_objects.loc[objects_oi.index[longest_idx], 'end_volume'] = volume_ts.iloc[-1]

        # Recompute duration and area for the merged object
        _df_objects.loc[objects_oi.index[longest_idx], 'duration'] = end - start
        _df_objects.loc[objects_oi.index[longest_idx], 'area']     = float(len(distances[indices]))

        # Recompute mean spatial location
        _df_objects.loc[objects_oi.index[longest_idx], 'meanLocX'] = np.mean(cores[subset_id][indices, 1])
        _df_objects.loc[objects_oi.index[longest_idx], 'meanLocY'] = np.mean(cores[subset_id][indices, 0])

        # Recompute all volume time series descriptors for the merged object
        volume_abs = np.abs(volume_ts)

        volume_sign            = np.sum(volume_ts) / np.abs(np.sum(volume_ts))
        volume_areaUnderCurve  = np.sum(volume_abs)
        volume_maxAbsChange    = np.max(volume_abs)
        volume_tmaxAbsChange   = np.argmax(volume_abs)
        volume_meanChange      = np.mean(volume_abs)

        volume_slope     = np.append(np.diff(volume_abs), 0)
        volume_maxSlope  = np.max(volume_slope)
        volume_tmaxSlope = np.argmax(volume_slope)
        volume_minSlope  = np.min(volume_slope)
        volume_tminSlope = np.argmin(volume_slope)
        volume_meanSlope = np.mean(volume_slope)

        volume_accs    = np.append(np.diff(volume_slope), 0)
        volume_maxAcc  = np.max(volume_accs)
        volume_tmaxAcc = np.argmax(volume_accs)
        volume_minAcc  = np.min(volume_accs)
        volume_tminAcc = np.argmin(volume_accs)
        volume_meanAcc = np.mean(volume_accs)

        volume_accAtMaxChange = volume_accs[volume_tmaxAbsChange]

        updates = {
            'volume_sign': volume_sign, 'volume_areaUnderCurve': volume_areaUnderCurve,
            'volume_maxAbsChange': volume_maxAbsChange, 'volume_tmaxAbsChange': volume_tmaxAbsChange,
            'volume_meanChange': volume_meanChange, 'volume_maxSlope': volume_maxSlope,
            'volume_tmaxSlope': volume_tmaxSlope, 'volume_minSlope': volume_minSlope,
            'volume_tminSlope': volume_tminSlope, 'volume_meanSlope': volume_meanSlope,
            'volume_maxAcc': volume_maxAcc, 'volume_tmaxAcc': volume_tmaxAcc,
            'volume_minAcc': volume_minAcc, 'volume_tminAcc': volume_tminAcc,
            'volume_meanAcc': volume_meanAcc, 'volume_accAtMaxChange': volume_accAtMaxChange,
        }
        for col, val in updates.items():
            _df_objects.loc[objects_oi.index[longest_idx], col] = val

        # Drop the shorter objects that have been absorbed into the representative
        _objects_oi = objects_oi.drop(index=objects_oi.index[longest_idx])
        _df_objects = _df_objects.drop(_objects_oi.index)

df_objects = _df_objects.copy()

# save the merged DataFrame for future runs so we don't have to repeat the expensive merging step
df_objects.to_pickle(os.path.join(directory, 'df_objects_filtered.pkl')) # filtered and merged

# ---------------------------------------------------------------------------
# SOM run parameters
# ---------------------------------------------------------------------------
# All parameters are collected into a dict, persisted as JSON, and used
# throughout the rest of the script so that each run is fully reproducible.

params = {
    'resample_size': args.rsize,        # Number of time steps after resampling
    'ts_feature':    args.ts_feature,   # Column name of the time series feature
    'features':      args.features,     # Scalar feature columns for SOM input
    'rows':          args.rows,         # SOM grid rows
    'cols':          args.cols,         # SOM grid columns
    'sigma':         args.sigma,        # SOM neighbourhood radius
    'topology':      args.topology,     # 'rectangular' or 'hexagonal'
    'name':          datetime.now().strftime("%Y%m%d_%H%M%S"),
    'mda':           args.mda,          # 1 = use MDA ordering, 0 = random order
}
params['run_directory'] = os.path.join(som_directory, params['name'])

os.makedirs(params['run_directory'], exist_ok=True)

with open(os.path.join(params['run_directory'], params['name'] + '.json'), 'w') as f:
    json.dump(params, f, indent=4)


# ---------------------------------------------------------------------------
# Step 4: Resample time series features to a fixed length
# ---------------------------------------------------------------------------
# The raw time series have variable lengths (each object spans a different
# number of epochs). TimeSeriesResampler interpolates them to a common fixed
# length so they can be stacked into a regular 2-D array.

seeds_centered_resampled = []
volume_ts_resampled      = []

for i, object in df_objects.iterrows():
    seeds_centered_resampled.append(
        np.array(TimeSeriesResampler(params['resample_size'])
                 .fit_transform(object['seed_centered'])[0, :, 0].tolist())
    )
    volume_ts_resampled.append(
        np.array(TimeSeriesResampler(params['resample_size'])
                 .fit_transform(object['volume_ts'])[0, :, 0].tolist())
    )

df_objects['seed_centered_resampled'] = seeds_centered_resampled
df_objects['volume_ts_resampled']     = volume_ts_resampled
df_objects['ts_feature']              = df_objects[params['ts_feature']]


# ---------------------------------------------------------------------------
# Step 5: Feature selection and scaling
# ---------------------------------------------------------------------------
# Erosion and deposition objects are trained on separate SOMs because their
# change patterns have fundamentally different dynamics. Within each subset:
#   - Scalar features are independently min–max scaled to [0, 1].
#   - Time series features are globally min–max scaled across all samples
#     and then down-weighted by 1/resample_size so that each individual time
#     step contributes the same total weight as a single scalar feature.

def TScaler(timeseries, resample_size):
    """
    Globally min–max scale a set of variable-length time series to [0, 1].

    Parameters
    ----------
    timeseries   : array-like of pd.Series or np.ndarray
        Collection of time series, each of length `resample_size`.
    resample_size : int
        Expected length of each time series after resampling.

    Returns
    -------
    timeseries_rescaled : np.ndarray of shape (n_samples, resample_size)
    """
    _timeseries = np.zeros((timeseries.shape[0], resample_size))
    for i, serie in enumerate(timeseries):
        _timeseries[i] = serie

    min_val = _timeseries.min()
    max_val = _timeseries.max()
    timeseries_rescaled = np.zeros_like(_timeseries)
    for i in range(_timeseries.shape[0]):
        timeseries_rescaled[i, :] = (_timeseries[i, :] - min_val) / (max_val - min_val)
    return timeseries_rescaled


features             = params['features']
selected_df_objects  = df_objects[features]

# Split by sign before scaling so the two SOMs are fully independent
selected_deposition_df_objects = selected_df_objects[selected_df_objects['seed_sign'] ==  1].copy()
selected_erosion_df_objects    = selected_df_objects[selected_df_objects['seed_sign'] == -1].copy()

# Separate the time series column from scalar features for independent scaling and drop the seed_sign column since it's redundant with the separate SOMs
features_deposition_arr = selected_deposition_df_objects.drop(['ts_feature', 'seed_sign'], axis=1)
features_erosion_arr    = selected_erosion_df_objects.drop(['ts_feature', 'seed_sign'], axis=1)
seeds_deposition_arr    = selected_deposition_df_objects['ts_feature']
seeds_erosion_arr       = selected_erosion_df_objects['ts_feature']

# Min–max scale scalar features independently for each sign class
features_deposition_arr_scaled = MinMaxScaler().fit_transform(features_deposition_arr)
features_erosion_arr_scaled    = MinMaxScaler().fit_transform(features_erosion_arr)

# Globally scale time series features and then down-weight per time step
seeds_deposition_arr_scaled = TScaler(seeds_deposition_arr, params['resample_size'])
seeds_erosion_arr_scaled    = TScaler(seeds_erosion_arr,    params['resample_size'])
seeds_deposition_arr_scaled *= (1 / params['resample_size'])
seeds_erosion_arr_scaled    *= (1 / params['resample_size'])

# Concatenate scalar and time series features into a single input vector
all_deposition_arr_scaled = np.hstack((features_deposition_arr_scaled, seeds_deposition_arr_scaled))
all_erosion_arr_scaled    = np.hstack((features_erosion_arr_scaled,    seeds_erosion_arr_scaled))


# ---------------------------------------------------------------------------
# Maximum Dissimilarity Analysis (MDA)
# ---------------------------------------------------------------------------
# MDA orders the training samples so the SOM sees the most dissimilar
# examples first, which can improve convergence compared to random ordering.
# The pairwise dissimilarity matrix (Euclidean distances) is computed once
# and the ranked index list is cached so subsequent runs skip the expensive
# O(n²) computation.

def dissimilarity_matrix(data):
    """
    Compute the full pairwise Euclidean dissimilarity matrix.

    Parameters
    ----------
    data : np.ndarray of shape (n_samples, n_features)

    Returns
    -------
    dissimilarity : np.ndarray of shape (n_samples, n_samples)
    """
    n = len(data)
    dissimilarity = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                if (i % 100 == 0) and (j == 0):
                    print(i)
                dissimilarity[i, j] = np.linalg.norm(data[i, :] - data[j, :])
    return dissimilarity


def max_dissimilarity_sampling(data, k):
    """
    Rank all samples by Maximum Dissimilarity Analysis.

    Starts from the two most dissimilar samples and iteratively adds the
    sample that is most dissimilar (on average) from the already-selected set.

    Parameters
    ----------
    data : np.ndarray of shape (n_samples, n_features)
    k    : int  Number of samples to rank (typically = n_samples).

    Returns
    -------
    ranked_indices  : list of int  Samples ordered from most to least dissimilar.
    dissimilarity   : np.ndarray   The full pairwise dissimilarity matrix.
    """
    dissimilarity        = dissimilarity_matrix(data)
    dissimilarity_masked = np.ma.array(dissimilarity)

    # Initialise with the globally most dissimilar pair
    start_seeds    = np.unravel_index(dissimilarity.argmax(), dissimilarity.shape)
    ranked_indices = list(start_seeds)

    for i in range(k - 2):
        dissimilarity_masked[:, ranked_indices] = np.ma.masked
        dissimilarity_to_selected = dissimilarity_masked[ranked_indices]
        if (i % 100) == 0:
            print(i)
        max_dissimilarity_index = np.nanargmax(np.nanmean(dissimilarity_to_selected, axis=0))
        ranked_indices.append(max_dissimilarity_index)

    return ranked_indices, dissimilarity


# ---------------------------------------------------------------------------
# Step 6: Train SOMs
# ---------------------------------------------------------------------------

rows, cols = params['rows'], params['cols']

# Instantiate separate SOMs for deposition and erosion with identical settings
som_kwargs = dict(
    sigma=params['sigma'],
    learning_rate=1.0,
    random_seed=42,
    topology=params['topology'],
    activation_distance='manhattan',
)
deposition_som = MiniSom(rows, cols, all_deposition_arr_scaled.shape[1], **som_kwargs)
erosion_som    = MiniSom(rows, cols, all_erosion_arr_scaled.shape[1],    **som_kwargs)

if params['mda']:
    # Use cached MDA indices if available, otherwise compute and cache them
    dep_mda_path = os.path.join(params['run_directory'], 'ranked_indices_deposition.npy')
    ero_mda_path = os.path.join(params['run_directory'], 'ranked_indices_erosion.npy')

    if not os.path.isfile(dep_mda_path) and not os.path.isfile(ero_mda_path):
        deposition_ranked_indices, _ = max_dissimilarity_sampling(
            all_deposition_arr_scaled, all_deposition_arr_scaled.shape[0])
        erosion_ranked_indices,    _ = max_dissimilarity_sampling(
            all_erosion_arr_scaled,    all_erosion_arr_scaled.shape[0])
        np.save(dep_mda_path, np.array(deposition_ranked_indices))
        np.save(ero_mda_path, np.array(erosion_ranked_indices))

    deposition_ranked_indices = np.load(dep_mda_path)
    erosion_ranked_indices    = np.load(ero_mda_path)

    # Train with MDA ordering (random_order=False preserves the MDA sequence)
    deposition_som.train(all_deposition_arr_scaled[deposition_ranked_indices], 20_000,
                         random_order=False, verbose=True)
    erosion_som.train(all_erosion_arr_scaled[erosion_ranked_indices], 20_000,
                      random_order=False, verbose=True)
else:
    # Train with random ordering (standard approach)
    deposition_som.train(all_deposition_arr_scaled, 20_000, random_order=True, verbose=True)
    erosion_som.train(all_erosion_arr_scaled,        20_000, random_order=True, verbose=True)

# Map every training sample to its Best Matching Unit (BMU)
deposition_win_map     = deposition_som.win_map(all_deposition_arr_scaled)
erosion_win_map        = erosion_som.win_map(all_erosion_arr_scaled)
deposition_win_map_idx = deposition_som.win_map(all_deposition_arr_scaled, return_indices=True)
erosion_win_map_idx    = erosion_som.win_map(all_erosion_arr_scaled,        return_indices=True)

deposition_weights = deposition_som.get_weights()
erosion_weights    = erosion_som.get_weights()

# Persist SOM quality metrics
with open(os.path.join(params['run_directory'], 'scores.txt'), 'w') as f:
    f.write(f'deposition topographic error: {deposition_som.topographic_error(all_deposition_arr_scaled)}\n')
    f.write(f'deposition quantization error: {deposition_som.quantization_error(all_deposition_arr_scaled)}\n')
    f.write(f'erosion topographic error: {erosion_som.topographic_error(all_erosion_arr_scaled)}\n')
    f.write(f'erosion quantization error: {erosion_som.quantization_error(all_erosion_arr_scaled)}\n')

_df_objects_single_features_only_erosion    = df_objects[df_objects.seed_sign == -1]
_df_objects_single_features_only_deposition = df_objects[df_objects.seed_sign ==  1]


# ---------------------------------------------------------------------------
# Write BMU node assignments back to df_objects
# ---------------------------------------------------------------------------
# SOM node positions (row, col) are linearised to a scalar:
#   scalar_position = col * n_rows + row

df_objects_deposition = df_objects[df_objects['seed_sign'] ==  1].copy()
df_objects_deposition.reset_index(inplace=True, drop=True)
df_objects_deposition['som_node'] = np.nan
df_objects['som_node']            = np.nan

for position, idxs in deposition_win_map_idx.items():
    scalar_position = position[1] * rows + position[0]
    for idx in idxs:
        df_objects_deposition.loc[idx, 'som_node'] = scalar_position
        df_objects.loc[df_objects_deposition.loc[idx, 'original_object_idx'], 'som_node'] = scalar_position

df_objects_erosion = df_objects[df_objects['seed_sign'] == -1].copy()
df_objects_erosion.reset_index(inplace=True, drop=True)
df_objects_erosion['som_node'] = np.nan

for position, idxs in erosion_win_map_idx.items():
    scalar_position = position[1] * rows + position[0]
    for idx in idxs:
        df_objects_erosion.loc[idx, 'som_node'] = scalar_position
        df_objects.loc[df_objects_erosion.loc[idx, 'original_object_idx'], 'som_node'] = scalar_position


# ---------------------------------------------------------------------------
# Visualisation helpers: per-feature SOM heat maps
# ---------------------------------------------------------------------------
# For each column in df_objects, a heat map showing the mean (and std) of
# that feature per SOM node is saved to the run directory.

def plot_som_feature(feature, win_map_idx, sign_label, sign_filter, run_dir, n_rows, n_cols):
    """
    Save mean and std heat maps of a single scalar feature on a SOM grid.

    Parameters
    ----------
    feature     : str   Column name in df_objects.
    win_map_idx : dict  Mapping of (row, col) BMU position → array of sample indices.
    sign_label  : str   'erosion' or 'deposition' (used for file naming).
    sign_filter : int   1 or -1 to select the relevant subset of df_objects.
    run_dir     : str   Output directory path.
    n_rows      : int   Number of SOM rows.
    n_cols      : int   Number of SOM columns.
    """
    df_subset      = df_objects[df_objects['seed_sign'] == sign_filter]
    mean_grid      = np.zeros((n_rows, n_cols))
    std_grid       = np.zeros((n_rows, n_cols))

    try:
        for position, idxs in win_map_idx.items():
            mean_grid[position[0], position[1]] = np.nanmean(df_subset[feature].to_numpy()[idxs])

        mean_grid[mean_grid == 0] = np.nan
        plt.figure()
        if feature == 'seedLocY':
            plt.imshow(mean_grid + 250, cmap='GnBu_r')
            plt.colorbar(label='Cross-shore location (berm = 0, m)')
        else:
            plt.imshow(mean_grid, cmap='viridis_r')
            plt.colorbar()
        plt.title(feature)
        s = re.sub('[/.]', '', f'{feature}_som')
        plt.savefig(os.path.join(run_dir, f'{sign_label}_{s}.png'))

        for position, idxs in win_map_idx.items():
            std_grid[position[0], position[1]] = np.nanstd(df_subset[feature].to_numpy()[idxs])

        std_grid[std_grid == 0] = np.nan
        plt.figure()
        plt.imshow(std_grid, cmap='viridis_r')
        plt.colorbar()
        plt.title(feature)
        s = re.sub('[/.]', '', f'std_{feature}_som')
        plt.savefig(os.path.join(run_dir, f'{sign_label}_{s}.png'))
    except Exception:
        pass  # Skip features that cannot be plotted (e.g. non-numeric columns)


# for feature in df_objects.columns:
#     plot_som_feature(feature, erosion_win_map_idx,    'erosion',    -1, params['run_directory'], rows, cols)
#     plot_som_feature(feature, deposition_win_map_idx, 'deposition',  1, params['run_directory'], rows, cols)


# ---------------------------------------------------------------------------
# Visualisation: SOM grid with mean time series per node
# ---------------------------------------------------------------------------
# Each SOM node cell displays the mean time series of all objects mapped to
# it. Cell background colour encodes the mean planimetric area of the node.

def plot_som_grid(win_map_idx, seeds_arr, df, sign_label, run_dir, n_rows, n_cols, resample_size):
    """
    Plot the full SOM grid with mean time series and area-coloured backgrounds.

    Parameters
    ----------
    win_map_idx   : dict  BMU position → sample indices.
    seeds_arr     : array-like  Resampled time series for the relevant sign class.
    df            : pd.DataFrame  Filtered object DataFrame for the relevant sign class.
    sign_label    : str  'erosion' or 'deposition'.
    run_dir       : str  Output directory.
    n_rows, n_cols: int  SOM grid dimensions.
    resample_size : int  Number of resampled time steps.
    """
    # Stack the time series into a 2-D array (samples × time steps)
    seeds_resampled = np.zeros((seeds_arr.shape[0], resample_size))
    for i, serie in enumerate(seeds_arr):
        seeds_resampled[i] = serie

    norm   = Normalize(vmin=df.area.quantile(0.05), vmax=df.area.quantile(0.95), clip=True)
    mapper = cm.ScalarMappable(norm=norm, cmap=cm.viridis_r)

    # Pre-compute mean area per node for background colouring
    area_means = {pos: np.nanmean(df['area'].iloc[idxs])
                  for pos, idxs in win_map_idx.items()}

    fig      = plt.figure(figsize=(24, 16))
    the_grid = GridSpec(n_rows, n_cols, fig)

    for position, idxs in win_map_idx.items():
        ax            = plt.subplot(the_grid[position[0], position[1]])
        mean_duration = np.nanmean(df.duration.to_numpy()[idxs])
        if np.isnan(mean_duration):
            continue

        mean_ts = np.nanmean(seeds_resampled[idxs, :], axis=0)

        # Adaptive x-axis tick spacing based on mean object duration
        if mean_duration < 100:
            major_xticks = np.arange(0, mean_duration, 50)
            ax.set_xticks(major_xticks)
            plt.grid(visible=True, which='major', axis='x')
        elif mean_duration < 400:
            major_xticks = np.arange(0, mean_duration, 100)
            ax.set_xticks(major_xticks)
            plt.grid(visible=True, which='both', axis='x')
        else:
            major_xticks = np.arange(0, mean_duration, 400)
            minor_xticks = np.arange(0, mean_duration, 100)
            ax.set_xticks(major_xticks)
            ax.set_xticks(minor_xticks, minor=True)
            plt.grid(visible=True, which='both', axis='x')

        plt.plot(np.linspace(0, mean_duration, resample_size), mean_ts, color='white')
        ax.patch.set_facecolor(mapper.to_rgba(area_means[position]))
        plt.title(f"N={len(idxs)}", y=0.95, fontsize=14, fontweight='bold')

        if position[0] == (n_rows - 1) and position[1] == n_cols // 2:
            plt.xlabel('Duration (h)', fontweight='bold', size=20)
        if position[1] == 0 and position[0] == n_rows // 2:
            plt.ylabel('Height change (m)', fontweight='bold', size=20)

    the_grid.tight_layout(fig, rect=[0.05, 0.1, 0.95, 0.95])
    fig.subplots_adjust(left=0.5)

    # Add row and column axis labels outside the grid
    row_axes = fig.add_axes([0, 0.15, 0.05, 0.85])
    row_axes.axis('off')
    col_axes = fig.add_axes([0.05, 0.95, 0.9, 0.05])
    col_axes.axis('off')

    labs_row = np.arange(8, 0, -1)
    labs_col = np.arange(1, 9)
    locs_row = np.arange(0.03, 1.1, 0.12)
    locs_col = np.arange(0.08, 1.1, 0.124)

    for loc_row, lab_row, loc_col, lab_col in zip(locs_row, labs_row, locs_col, labs_col):
        col_axes.text(loc_col, 0.5, lab_col, size=20, fontweight='bold', ha='center', va='center')
        row_axes.text(0.5, loc_row, lab_row, size=20, fontweight='bold', ha='center', va='center')

    cbar_ax = fig.add_axes([0.05, 0.05, 0.9, 0.05])
    cbar    = fig.colorbar(mapper, cax=cbar_ax, orientation='horizontal')
    cbar.ax.tick_params(labelsize=15)
    cbar.set_label('Segment size in $m^2$', size=20, fontweight='bold')

    fig.savefig(os.path.join(run_dir, f'ts_area_{sign_label}_som.png'))
    plt.close(fig)


# plot_som_grid(erosion_win_map_idx,    seeds_erosion_arr,    df_objects_erosion,
#               'erosion',    params['run_directory'], rows, cols, params['resample_size'])
# plot_som_grid(deposition_win_map_idx, seeds_deposition_arr, df_objects_deposition,
#               'deposition', params['run_directory'], rows, cols, params['resample_size'])


# ---------------------------------------------------------------------------
# Step 7: Hierarchical agglomerative clustering of SOM nodes
# ---------------------------------------------------------------------------
# Rather than clustering individual objects directly, we first compute the
# mean feature vector of each occupied SOM node and then cluster those node
# centroids. This two-stage approach (SOM → hierarchical clustering) reduces
# sensitivity to outliers and computational cost.

def compute_mean_features(feature_arr, win_map_idx):
    """
    Compute the mean feature vector for every occupied SOM node.

    Parameters
    ----------
    feature_arr : np.ndarray  Scaled feature matrix (all objects).
    win_map_idx : dict        BMU position → sample indices.

    Returns
    -------
    means     : np.ndarray of shape (n_occupied_nodes, n_features)
    positions : np.ndarray of shape (n_occupied_nodes, 2)
    """
    means, positions = [], []
    for position, idxs in win_map_idx.items():
        means.append(np.nanmean(feature_arr[idxs], axis=0))
        positions.append(position)
    return np.array(means), np.array(positions)


mean_som_features_erosion_arr,    erosion_som_positions    = compute_mean_features(all_erosion_arr_scaled,    erosion_win_map_idx)
mean_som_features_deposition_arr, deposition_som_positions = compute_mean_features(all_deposition_arr_scaled, deposition_win_map_idx)

# Remove nodes with no assigned objects (produces NaN mean vectors)
non_nan_erosion = np.unique(np.nonzero(~np.isnan(mean_som_features_erosion_arr))[0])
mean_som_features_erosion_arr = mean_som_features_erosion_arr[non_nan_erosion, :]
erosion_som_positions         = erosion_som_positions[non_nan_erosion, :]

non_nan_deposition = np.unique(np.nonzero(~np.isnan(mean_som_features_deposition_arr))[0])
mean_som_features_deposition_arr = mean_som_features_deposition_arr[non_nan_deposition, :]
deposition_som_positions         = deposition_som_positions[non_nan_deposition, :]

# Linearise 2-D positions to scalar node IDs for downstream referencing
erosion_som_positions_int    = [p[1] * rows + p[0] for p in erosion_som_positions]
deposition_som_positions_int = [p[1] * rows + p[0] for p in deposition_som_positions]
erosion_som_positions_int    = np.array(erosion_som_positions_int)
deposition_som_positions_int = np.array(deposition_som_positions_int)


# --- Silhouette analysis: choose optimal clustering threshold ---
# Silhouette scores are computed over a range of distance thresholds to
# guide the selection of the two clustering levels (fine / coarse).

def compute_silhouette_score(mean_features, threshold):
    """
    Fit agglomerative clustering at a given distance threshold and return
    the silhouette score.
    """
    labels = AgglomerativeClustering(
        n_clusters=None, metric='manhattan', linkage='average',
        distance_threshold=threshold,
    ).fit_predict(mean_features)
    return silhouette_score(mean_features, labels)


thresholds                  = np.arange(0.1, 0.5, 0.01)
silhouette_scores_deposition = [compute_silhouette_score(mean_som_features_deposition_arr, t) for t in thresholds]
silhouette_scores_erosion    = [compute_silhouette_score(mean_som_features_erosion_arr,    t) for t in thresholds]

# Plot silhouette scores to visually identify good clustering thresholds
plt.figure()
plt.plot(thresholds,silhouette_scores_deposition, label='deposition SOM') # 0.33, 0.18
plt.plot(thresholds,silhouette_scores_erosion, label='erosion SOM') # 0.43, 0.21
plt.legend()
plt.savefig(os.path.join(params['run_directory'], 'silhouette_scores.png'))
plt.close()

# --- Clustering ---

def cluster_som(mean_features_arr, distance_threshold):
    """
    Apply agglomerative clustering (Manhattan distance, average linkage) to
    SOM node mean feature vectors.

    Parameters
    ----------
    mean_features_arr  : np.ndarray  Node mean feature vectors.
    distance_threshold : float       Cut-off distance for forming flat clusters.

    Returns
    -------
    cluster_labels : np.ndarray of int  Cluster ID per node.
    """
    return AgglomerativeClustering(
        n_clusters=None, metric='manhattan', linkage='average',
        distance_threshold=distance_threshold,
    ).fit(mean_features_arr).labels_




# --- Apply clustering at coarse thresholds and visualise ---
big_erosion_t = args.erosion_cluster_threshold
big_deposition_t = args.deposition_cluster_threshold

erosion_som_big_cluster_labels      = cluster_som(mean_som_features_erosion_arr,    big_erosion_t)
deposition_som_big_cluster_labels   = cluster_som(mean_som_features_deposition_arr, big_deposition_t)


def plot_dendrogram_som(mean_features_arr, som_positions, cluster_labels, title, distance_threshold, directory):
    Z = linkage(mean_features_arr, method='average', metric='cityblock')  # cityblock = manhattan
    n = len(cluster_labels)

    # Same colormap as plot_clusters_hex
    max_label = len(np.unique(cluster_labels))
    cmap = plt.get_cmap('tab20', max_label + 1)

    # Map each node (leaf and internal) to its cluster label.
    # Leaves 0..n-1 map directly to cluster_labels.
    # Internal nodes n..2n-2: inherit color only if both children share the same cluster.
    node_cluster = {i: cluster_labels[i] for i in range(n)}
    link_color_map = {}

    for i, (left, right, dist, _) in enumerate(Z):
        left, right = int(left), int(right)
        left_cl = node_cluster.get(left, -1)
        right_cl = node_cluster.get(right, -1)
        node_id = n + i

        if left_cl == right_cl and left_cl != -1:
            node_cluster[node_id] = left_cl
            link_color_map[node_id] = mcolors.to_hex(cmap(left_cl))
        else:
            node_cluster[node_id] = -1
            link_color_map[node_id] = '#808080'  # grey for above-threshold merges

    # Convert minisom (x, y) positions to "C1", "A3" etc.
    # x = horizontal axis (column → A-H), y = vertical with y=0 at bottom
    # so row number = n_rows - y  (row 1 is at the top of the SOM plot)
    n_rows = max(p[1] for p in som_positions) + 1
    def pos_to_label(pos):
        return f"{chr(ord('A') + pos[0])}{n_rows - pos[1]}"

    labels = [pos_to_label(pos) for pos in som_positions]

    fig, ax = plt.subplots(figsize=(14, 6))
    dend = dendrogram(
        Z,
        link_color_func=lambda k: link_color_map.get(k, '#808080'),
        ax=ax,
        no_labels=True,  # suppress default labels; we draw coloured ones below
    )

    # scipy draws the segment from a leaf to its parent merge using the PARENT merge's
    # color. Single-node clusters always merge above threshold so their line is grey.
    # find each leaf's parent-merge height via icoord/dcoord, then overplot in
    # the correct cluster color.
    leaf_to_parent_h = {}
    for icoord_row, dcoord_row in zip(dend['icoord'], dend['dcoord']):
        x1, _, x2, _ = icoord_row
        h1, H, _, h2 = dcoord_row
        if h1 == 0:
            leaf_to_parent_h[x1] = H
        if h2 == 0:
            leaf_to_parent_h[x2] = H

    for i, leaf_idx in enumerate(dend['leaves']):
        x_pos = 10 * i + 5
        cl = cluster_labels[leaf_idx]
        color = mcolors.to_hex(cmap(cl))
        H = leaf_to_parent_h.get(x_pos, 0)
        ax.plot([x_pos, x_pos], [0, H], color=color, linewidth=1.5)

    # Draw coloured leaf labels using a blended transform (data-x, axes-fraction-y)
    # so they sit at a fixed distance below the axis regardless of the data range.
    # clip_on=False lets them render outside the axes box.
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for i, leaf_idx in enumerate(dend['leaves']):
        x_pos = 10 * i + 10
        cl = cluster_labels[leaf_idx]
        color = mcolors.to_hex(cmap(cl))
        ax.text(x_pos, -0.01, labels[leaf_idx],
                ha='right', va='top', rotation=90, fontsize=8, color=color,
                transform=trans, clip_on=False)

    ax.axhline(y=distance_threshold, color='r', linestyle='--', linewidth=1, label=f'threshold={distance_threshold}')
    ax.set_title(title)
    ax.set_xlabel('SOM node', labelpad=18)
    ax.set_ylabel('Manhattan distance')
    ax.legend()
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(directory, bbox_inches='tight', dpi=150)
     

plot_dendrogram_som(
    mean_som_features_erosion_arr,
    erosion_som_positions,
    erosion_som_big_cluster_labels,
    'Erosion SOM — Hierarchical Clustering Dendrogram',
    big_erosion_t,
    os.path.join(params['run_directory'], f'erosion_dendrogram_{big_erosion_t}.png')
)

plot_dendrogram_som(
    mean_som_features_deposition_arr,
    deposition_som_positions,
    deposition_som_big_cluster_labels,
    'Deposition SOM — Hierarchical Clustering Dendrogram',
    big_deposition_t,
    os.path.join(params['run_directory'], f'deposition_dendrogram_{big_deposition_t}.png')
)

# Visualise the SOM node mean feature vectors in the PCA space defined by all samples.

# PCA space defined by all samples; mean feature vectors of each SOM node projected in.
for mean_feats, positions, labels, all_arr, win_map, label_str, fname in [
    (mean_som_features_erosion_arr,    erosion_som_positions,    erosion_som_big_cluster_labels,
     all_erosion_arr_scaled,    erosion_win_map_idx,    'Erosion',
     f'erosion_pca_allsamples_meanfeats_{big_erosion_t}.png'),
    (mean_som_features_deposition_arr, deposition_som_positions, deposition_som_big_cluster_labels,
     all_deposition_arr_scaled, deposition_win_map_idx, 'Deposition',
     f'deposition_pca_allsamples_meanfeats_{big_deposition_t}.png'),
]:

    pca_all = PCA(n_components=2)
    pca_all.fit(all_arr)
    var1, var2 = pca_all.explained_variance_ratio_ * 100

    node_coords   = pca_all.transform(mean_feats)
    sample_coords = pca_all.transform(all_arr)

    n_rows = max(p[1] for p in positions) + 1
    def pos_to_label(pos):
        return f"{chr(ord('A') + pos[0])}{n_rows - pos[1]}"

    max_label = len(np.unique(labels))
    cmap = plt.get_cmap('tab20', max_label + 1)

    sample_cluster = np.full(len(all_arr), -1, dtype=int)
    for node_idx, pos in enumerate(positions):
        sample_cluster[win_map[(pos[0], pos[1])]] = labels[node_idx]
    valid = sample_cluster >= 0
    sample_colors = [mcolors.to_hex(cmap(cl)) for cl in sample_cluster[valid]]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(sample_coords[valid, 0], sample_coords[valid, 1],
               c=sample_colors, s=15, alpha=0.5, linewidths=0, zorder=1)

    for idx, (x, y) in enumerate(node_coords):
        color = mcolors.to_hex(cmap(labels[idx]))
        ax.scatter(x, y, color=color, s=80, zorder=3, edgecolors='k', linewidths=0.5)
        ax.text(x, y, f'  {pos_to_label(positions[idx])}', fontsize=7, va='center', color=color)

    ax.set_xlim(-0.5, 0.6)
    ax.set_ylim(-0.1,0.2)
    ax.axhline(0, color='k', linewidth=0.5, linestyle='--')
    ax.axvline(0, color='k', linewidth=0.5, linestyle='--')
    ax.set_xlabel(f'PC1 ({var1:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({var2:.1f}% variance)')
    ax.set_title(f'{label_str} SOM projected on PCA of all samples, mean feature vector positions')
    # Legend
    import matplotlib.lines as mlines
    legend_handles = [
        mlines.Line2D([], [], marker='o', color='w', markerfacecolor='grey',
                      markeredgecolor='grey', markersize=5, label='4D-OBCs'),
        mlines.Line2D([], [], marker='o', color='w', markerfacecolor='grey',
                      markeredgecolor='k', markersize=9, label='SOM node'),
    ]
    ax.legend(handles=legend_handles, loc='best', framealpha=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(params['run_directory'], fname), bbox_inches='tight', dpi=150)
     


# ---------------------------------------------------------------------------
# Step 8: Write cluster labels back to df_objects and save all as a new pickle file
# ---------------------------------------------------------------------------

for position, big_cluster in zip(
        erosion_som_positions, erosion_som_big_cluster_labels):
    for idx in erosion_win_map_idx[(position[0], position[1])]:
        df_objects_erosion.loc[idx, 'big_cluster']   = big_cluster
        orig_idx = df_objects_erosion.loc[idx, 'original_object_idx']
        df_objects.loc[orig_idx, 'big_cluster']   = big_cluster

for position, big_cluster in zip(
        deposition_som_positions, deposition_som_big_cluster_labels):
    for idx in deposition_win_map_idx[(position[0], position[1])]:
        df_objects_deposition.loc[idx, 'big_cluster']   = big_cluster
        orig_idx = df_objects_deposition.loc[idx, 'original_object_idx']
        df_objects.loc[orig_idx, 'big_cluster']   = big_cluster

df_objects.to_pickle(os.path.join(params['run_directory'], 'df_objects_grouped.pkl'))



# Visualise the main plot
# mean time series of each SOM node as a line plot overlaid on the hexagonal cell representing that node. The cell background colour encodes the mean value of a selected feature (e.g. area) for the objects mapped to that node, and the cell border colour encodes the cluster label.


def plot_timeseries_hex(type,  som, df, feature, feature2, win_map):
    xx,yy = som.get_euclidean_coordinates()
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_aspect('equal')
    # or just a regular norm
    if feature == 'seedLocY':
        norm = Normalize(vmin=-60, vmax=80, clip=True) #or Lognorm
        mapper = cm.ScalarMappable(norm=norm, cmap='GnBu_r')
    else:
        norm = Normalize(vmin=df[feature].quantile(0.05), vmax=df[feature].quantile(0.95), clip=True) #or Lognorm
        mapper = cm.ScalarMappable(norm=norm, cmap='cividis_r')

    norm2 = Normalize(vmin=df[feature2].quantile(0.05), vmax=df[feature2].quantile(0.95), clip=True) #or Lognorm

    # mapper2 = cm.ScalarMappable(norm=norm2, cmap='plasma_r')

    norm2 = Normalize(vmin=df[feature2].min(), vmax=df[feature2].max() + 1, clip=True) #or Lognorm
    mapper2 = cm.ScalarMappable(norm=norm2, cmap='tab20')

    for idx, (x,y) in enumerate(win_map.keys()):
        idxs = win_map[(x,y)]
        if feature == 'seedLocY':
            som_mean_feature = np.nanmean(df[feature].to_numpy()[idxs]) + 250
        else:
            som_mean_feature = np.nanmean(df[feature].to_numpy()[idxs])
        color = mapper.to_rgba(som_mean_feature)

        som_mean_feature2 = np.nanmean(df[feature2].to_numpy()[idxs])

        color2 = mapper2.to_rgba(som_mean_feature2)

        hexagon = patches.RegularPolygon(
            (xx[x,y], yy[(x, y)]), 
            numVertices=6, 
            radius=0.52, 
            facecolor=color, 
            edgecolor=color2,
            lw=4
        )
        ax.add_patch(hexagon)

        # get mean time series at this position
        series_array = df['volume_ts_resampled'].iloc[idxs].tolist()

        avg_series = np.nanmean(series_array, axis=0)  # average time series

        avg_series = np.array(avg_series)


        y_vals = avg_series
        y_vals = y_vals - np.nanmin(y_vals)
        y_vals = y_vals / np.nanmax(y_vals)
        y_vals = y_vals * 0.6 - 0.3  # scale to fit inside hexagon

        x_vals = np.linspace(-0.3, 0.3, len(y_vals))  # centered around the hexagon center

        x_center = xx[x, y]
        y_center = yy[x, y]
        if feature == 'seedLocY' and som_mean_feature > 0:
            ax.plot(x_vals + x_center, y_vals + y_center, color='dimgray', linewidth=1)
        else:
            ax.plot(x_vals + x_center, y_vals + y_center, color='white', linewidth=1)



    ax.autoscale_view()
    ax.axis('off')



    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.2)
    cbar = fig.colorbar(mapper, cax=cax, orientation='vertical')

    cax2 = divider.append_axes('left', size='5%', pad=0.2)
    cbar2 = fig.colorbar(mapper2, cax=cax2, orientation='vertical')

    # remove punctuation from string
    s = f'{feature}_som'
    s.translate(str.maketrans('', '', string.punctuation))
    s = re.sub('[/.]', '', s)
    plt.savefig(os.path.join(params['run_directory'], f'{type}_' + s + '_ts.png'), dpi=300, transparent=True)

plot_timeseries_hex('deposition',  deposition_som, df_objects_deposition, 'seedLocY', 'big_cluster', deposition_win_map_idx)
plot_timeseries_hex('erosion',  erosion_som, df_objects_erosion, 'seedLocY', 'big_cluster', erosion_win_map_idx)



def get_hex_coords(i, j, size=1):
    # Flat-topped hexagons with stagger in x (i.e., row-based)
    x = i * np.sqrt(3) * size + (j % 2) * (np.sqrt(3)/2) * size
    y = j * 1.5 * size
    return x, y

def plot_hex_seasonal_counts(df, title_prefix):
    fig, axs = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True, constrained_layout=True)
    vmax = .5  # max count for color normalization

    # Precompute axis limits
    x_vals, y_vals = [], []
    seasons = ['a) Winter', 'b) Spring', 'd) Autumn', 'c) Summer']
    season_indices = [0, 1, 3, 2]  # match correct index to season name

    for idx, (i, season, ax) in enumerate(zip(season_indices, seasons, axs.flatten())):
        counts = df[df['season'] == i]['som_node'].value_counts().reindex(range(64), fill_value=0)
        total_counts = df['som_node'].value_counts().reindex(range(64), fill_value=0)
        counts = counts / total_counts  # normalize counts to total count per som_node
        # normalize counts to total count per som_node
        ax.set_title(f'{season}')
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])

        for node in range(64):
            row = node // 8
            col = node % 8
            x, y = get_hex_coords(col, row)
            x_vals.append(x)
            y_vals.append(y)
            count = counts[node]
            color = plt.cm.cividis(count / vmax)

            hexagon = patches.RegularPolygon(
                (x, y), numVertices=6, radius=0.95, orientation=np.radians(0),
                facecolor=color, edgecolor='grey'
            )
            ax.add_patch(hexagon)

    # Set x and y limits manually based on known SOM size
    margin = 1.5
    x_min, x_max = min(x_vals) - margin, max(x_vals) + margin
    y_min, y_max = min(y_vals) - margin, max(y_vals) + margin
    for ax in axs.flatten():
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap='cividis', norm=plt.Normalize(vmin=0, vmax=vmax))
    cbar = fig.colorbar(sm, ax=axs, orientation='horizontal', fraction=0.03, pad=0.01, extend='max')
    cbar.set_label('Fraction of 4D-OBCs initiated in SOM node')

    cbar.locator = MaxNLocator(integer=True)
    cbar.update_ticks()
    plt.savefig(os.path.join(params['run_directory'], f'{title_prefix.lower().replace(" ", "_")}_seasonal_counts.png'), dpi=300, bbox_inches='tight', transparent=True)



# Create also seasonal plots for deposition and erosion
# add seasonal information by using date_start, season 0, 1, 2, 3 for winter, spring, summer, autum
df_objects_deposition['season'] = df_objects_deposition.date_start.dt.month % 12 // 3
df_objects_erosion['season'] = df_objects_erosion.date_start.dt.month % 12 // 3

plot_hex_seasonal_counts(df_objects_deposition, 'Deposition 4D-OBCs')
plot_hex_seasonal_counts(df_objects_erosion, 'Erosion 4D-OBCs')


plt.close('all')

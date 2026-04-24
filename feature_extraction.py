#!/usr/bin/python
"""
Script to combine all subsets objects into one dataframe, and export, together with the
corepoints of each subset to analyse as one.

This script processes 4D-OBC (4D Object-Based Change) detection results stored as
py4dgeo SpatiotemporalAnalysis (.zip) files. For each detected change object, a set of
temporal and spatial features is extracted and stored in a single pandas DataFrame.
In addition, the corepoints, distances, and timestamps of each subset are exported as
NumPy arrays for downstream analysis.

Usage:
    python combine_subsets_commented.py --input <dir_with_zip_files> --output <output_dir>

author: d.c.hulskemper@tudelft.nl
"""

import py4dgeo
import numpy as np
import pandas as pd
import os
import argparse
from glob import glob
from pathlib import Path

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description=(
        "Compute features per 4D-OBC and combine in a dataframe. "
        "Also outputs corepoints and distances to separate .npy files."
    ),
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

parser.add_argument(
    '--input',
    help='Directory containing all subset .zip files (py4dgeo SpatiotemporalAnalysis archives).',
    nargs='?',
    type=str,
)

parser.add_argument(
    '--output',
    help='Directory to write output files to.',
    nargs='?',
    type=str,
)

args = parser.parse_args()


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def compute_features(subset_path, analysis, distances, corepoints, objects):
    """
    Compute temporal and spatial features for every change object in a subset.

    For each detected object the function extracts:

    Seed time series features (based on the single representative corepoint of
    the object, i.e. its 'seed'):
        - sign              : overall direction of change (erosion = -1 / deposition = +1)
        - areaUnderCurve    : cumulative absolute change over the object lifetime
        - maxAbsChange      : peak absolute change value
        - tmaxAbsChange     : epoch index at which peak absolute change occurs
        - meanChange        : mean absolute change over time
        - maxSlope          : maximum rate of change (first derivative)
        - tmaxSlope         : epoch index at maximum rate of change
        - minSlope          : minimum rate of change
        - tminSlope         : epoch index at minimum rate of change
        - meanSlope         : mean rate of change
        - maxAcc            : maximum acceleration (second derivative of change)
        - tmaxAcc           : epoch index at maximum acceleration
        - minAcc            : minimum acceleration
        - tminAcc           : epoch index at minimum acceleration
        - meanAcc           : mean acceleration
        - accAtMaxChange    : acceleration at the epoch of peak absolute change

    Volume time series features (same metrics applied to the spatially integrated
    volume change across all corepoints within the object):
        - (same set of descriptors as above, prefixed with 'volume_')

    Spatial / general features:
        - volume            : total cumulative volume change (m³, assuming 1 m² cell size)
        - end_volume        : net volume change at the final epoch
        - duration          : number of epochs the object spans
        - area              : number of corepoints (proxy for planimetric area, m²
                              if cell size is 1 m²)
        - meanLocX/Y        : mean XY coordinates of all corepoints in the object
        - seedLocX/Y        : XY coordinates of the seed corepoint

    Parameters
    ----------
    subset_path : str
        File path of the subset .zip archive (stored as metadata in the DataFrame).
    analysis : py4dgeo.SpatiotemporalAnalysis
        Loaded spatiotemporal analysis object for the current subset.
    distances : np.ndarray, shape (n_corepoints, n_epochs)
        Smoothed 4D distance array for the current subset.
    corepoints : np.ndarray, shape (n_corepoints, 3)
        XYZ coordinates of all corepoints in the current subset.
    objects : list of py4dgeo.ObjectByChange
        List of detected change objects to process.

    Returns
    -------
    df_objects : pd.DataFrame
        One row per valid change object with all computed features as columns.
    """

    # ------------------------------------------------------------------
    # Initialise per-object feature lists
    # These lists are populated inside the loop and assembled into a
    # DataFrame at the end.
    # ------------------------------------------------------------------

    indicess      = []   # indices of corepoints belonging to each object
    subset_ids    = []   # source subset path (for traceability)

    seed_idxs     = []   # global corepoint index of the seed point
    seeds         = []   # raw seed distance time series (sliced to object lifetime)
    seeds_centered = []  # seed time series shifted to start at 0
    seeds_abs     = []   # absolute values of the centered seed time series

    object_ids    = []   # sequential object identifier within the subset
    starts        = []   # start epoch index (object.start_epoch - 1 for context)
    ends          = []   # end epoch index   (object.end_epoch  + 1, capped at array length)
    date_starts   = []   # absolute timestamps at the start epoch
    date_ends     = []   # absolute timestamps at the end epoch

    # Convert relative time deltas to absolute timestamps once for the whole subset
    timestamps = analysis.reference_epoch.timestamp + np.array(analysis.timedeltas)

    # --- Seed time series descriptors ---
    seed_signs           = []
    seed_areaUnderCurves = []
    seed_maxAbsChanges   = []
    seed_tmaxAbsChanges  = []
    seed_meanChanges     = []

    seed_maxSlopes  = []
    seed_tmaxSlopes = []
    seed_minSlopes  = []
    seed_tminSlopes = []
    seed_meanSlopes = []

    seed_maxAccs  = []
    seed_tmaxAccs = []
    seed_minAccs  = []
    seed_tminAccs = []
    seed_meanAccs = []

    seed_accAtMaxChanges = []

    # --- Volume / spatial descriptors ---
    volumes   = []   # total volume change integrated over all corepoints and epochs
    durations = []   # object lifetime in number of epochs
    areas     = []   # number of corepoints (proxy for planimetric area)

    meanLocXs = []
    meanLocYs = []
    seedLocXs = []
    seedLocYs = []

    volume_tss = []  # volume change time series (one value per epoch)
    end_volumes = [] # net volume at the last epoch of the object

    # --- Volume time series descriptors (same metrics as seed, applied to volume_ts) ---
    volume_signs           = []
    volume_areaUnderCurves = []
    volume_maxAbsChanges   = []
    volume_tmaxAbsChanges  = []
    volume_meanChanges     = []

    volume_maxSlopes  = []
    volume_tmaxSlopes = []
    volume_minSlopes  = []
    volume_tminSlopes = []
    volume_meanSlopes = []

    volume_maxAccs  = []
    volume_tmaxAccs = []
    volume_minAccs  = []
    volume_tminAccs = []
    volume_meanAccs = []

    volume_accAtMaxChanges = []

    false_indices = []  # indices of objects skipped due to NaN values

    # Column order must match the order of the feature lists assembled at the end
    columns = [
        'subset_id', 'indices', 'object_id', 'seed_idx', 'seed', 'seed_centered',
        'seed_abs', 'start', 'end', 'date_start', 'date_end',
        'seed_sign', 'seed_areaUnderCurve', 'seed_maxAbsChange',
        'seed_tmaxAbsChange', 'seed_meanChange', 'seed_maxSlope', 'seed_tmaxSlope',
        'seed_minSlope', 'seed_tminSlope', 'seed_meanSlope', 'seed_maxAcc',
        'seed_tmaxAcc', 'seed_minAcc', 'seed_tminAcc', 'seed_meanAcc',
        'seed_accAtMaxChange', 'volume', 'duration', 'area', 'meanLocX', 'meanLocY',
        'seedLocX', 'seedLocY', 'volume_ts', 'volume_sign', 'volume_areaUnderCurve',
        'volume_maxAbsChange', 'volume_tmaxAbsChange', 'volume_meanChange',
        'volume_maxSlope', 'volume_tmaxSlope', 'volume_minSlope', 'volume_tminSlope',
        'volume_meanSlope', 'volume_maxAcc', 'volume_tmaxAcc', 'volume_minAcc',
        'volume_tminAcc', 'volume_meanAcc', 'volume_accAtMaxChange', 'end_volume',
    ]

    df_objects = pd.DataFrame(columns=columns)

    count = 0  # counter for objects discarded due to NaN time series

    # ------------------------------------------------------------------
    # Main loop: iterate over all detected change objects in the subset
    # ------------------------------------------------------------------
    for i, object in enumerate(objects):

        # Extend the object's temporal window by one epoch on each side to
        # capture the baseline state before onset and the recovery afterwards.
        start = object.start_epoch - 1
        end   = np.min([object.end_epoch + 1, distances.shape[1] - 1])

        object_id = i

        # ---- Seed time series ----------------------------------------
        # Extract the distance time series of the seed corepoint over the
        # object's temporal window.
        seed = distances[object.seed.index, start:end]

        # Center the time series at the first epoch so that all values
        # represent change relative to the state at object onset.
        seed_centered = seed - distances[object.seed.index, start]

        # Absolute centered time series (magnitude of change, sign discarded)
        seed_abs = np.abs(seed_centered)

        # Quality check: skip objects whose time series contain NaN values.
        # NaNs can appear when a corepoint falls outside the scan coverage
        # in too many epochs, resulting in no interpolation during the smoothing step.
        if np.any(np.isnan(seed_abs)):
            count += 1
            false_indices.append(i)
            continue

        # ---- Store metadata and raw time series ----------------------
        subset_ids.append(subset_path)
        indicess.append(object.indices)
        seed_idxs.append(object.seed.index)
        seeds.append(distances[object.seed.index, start:end])
        seeds_centered.append(seed_centered)
        seeds_abs.append(seed_abs)

        object_ids.append(object_id)
        starts.append(start)
        ends.append(end)
        date_starts.append(timestamps[start])
        date_ends.append(timestamps[end])

        # ---- Seed temporal feature extraction ------------------------

        # Sign: +1 for net deposition, -1 for net erosion
        seed_sign = np.nansum(seed_centered) / np.abs(np.nansum(seed_centered))
        seed_signs.append(seed_sign)

        # Area under the (absolute) curve: cumulative magnitude of change
        seed_areaUnderCurve = np.nansum(seed_abs)
        seed_areaUnderCurves.append(seed_areaUnderCurve)

        # Peak absolute change and the epoch at which it occurs
        seed_maxAbsChange  = np.nanmax(seed_abs)
        seed_tmaxAbsChange = np.nanargmax(seed_abs)
        seed_meanChange    = np.nanmean(seed_abs)
        seed_maxAbsChanges.append(seed_maxAbsChange)
        seed_tmaxAbsChanges.append(seed_tmaxAbsChange)
        seed_meanChanges.append(seed_meanChange)

        # First derivative (slope): rate of change between consecutive epochs.
        # A trailing zero is appended so the array length matches seed_abs.
        seed_slope    = np.append(np.diff(seed_abs), 0)
        seed_maxSlope = np.nanmax(seed_slope)
        seed_tmaxSlope = np.nanargmax(seed_slope)
        seed_minSlope  = np.nanmin(seed_slope)
        seed_tminSlope = np.nanargmin(seed_slope)
        seed_meanSlope = np.nanmean(seed_slope)
        seed_maxSlopes.append(seed_maxSlope)
        seed_tmaxSlopes.append(seed_tmaxSlope)
        seed_minSlopes.append(seed_minSlope)
        seed_tminSlopes.append(seed_tminSlope)
        seed_meanSlopes.append(seed_meanSlope)

        # Second derivative (acceleration): rate of change of the slope.
        # Again, a trailing zero maintains array length consistency.
        seed_accs    = np.append(np.diff(seed_slope), 0)
        seed_maxAcc  = np.nanmax(seed_accs)
        seed_tmaxAcc = np.nanargmax(seed_accs)
        seed_minAcc  = np.nanmin(seed_accs)
        seed_tminAcc = np.nanargmin(seed_accs)
        seed_meanAcc = np.nanmean(seed_accs)
        seed_maxAccs.append(seed_maxAcc)
        seed_tmaxAccs.append(seed_tmaxAcc)
        seed_minAccs.append(seed_minAcc)
        seed_tminAccs.append(seed_tminAcc)
        seed_meanAccs.append(seed_meanAcc)

        # Acceleration at the epoch of maximum absolute change
        # (indicates whether change was still accelerating at its peak)
        seed_accAtMaxChange = seed_accs[seed_tmaxAbsChange]
        seed_accAtMaxChanges.append(seed_accAtMaxChange)

        # ---- Volume and spatial feature extraction -------------------

        # Total volume change: sum of centered distances over all corepoints
        # in the object and all epochs. Assumes a cell size of 1 m².
        volume = np.nansum(
            distances[object.indices, start:end]
            - distances[object.seed.index, start].reshape(-1, 1)
        )
        volumes.append(volume)

        # Duration: number of epochs the object is active
        duration = end - start
        durations.append(duration)

        # Planimetric area: number of corepoints in the object (m² if cell size = 1 m²)
        area = len(distances[object.indices])
        areas.append(area)

        # Mean and seed XY locations (used for spatial context / mapping)
        # Note: corepoints array is assumed to be ordered (Y, X, Z) here
        meanLocX = np.nanmean(corepoints[object.indices, 1])
        meanLocY = np.nanmean(corepoints[object.indices, 0])
        seedLocX = corepoints[object.seed.index, 1]
        seedLocY = corepoints[object.seed.index, 0]
        meanLocXs.append(meanLocX)
        meanLocYs.append(meanLocY)
        seedLocXs.append(seedLocX)
        seedLocYs.append(seedLocY)

        # ---- Volume time series and its temporal descriptors ---------

        # Compute the centered distance change for every corepoint in the object
        # (rows = corepoints, columns = epochs), then sum spatially to obtain
        # a single volume change time series.
        tss = distances[object.indices, start:end] - distances[object.indices, start, None]
        volume_ts = pd.Series(np.nansum(tss, axis=0))  # axis=0: sum over corepoints
        volume_tss.append(volume_ts)

        # Net volume at the final epoch of the object
        end_volumes.append(volume_ts.iloc[-1])

        # Absolute volume time series (for magnitude-based metrics)
        volume_abs = np.abs(volume_ts)

        # Sign of the overall volume change (+1 deposition / -1 erosion)
        volume_sign = np.nansum(volume_ts) / np.abs(np.nansum(volume_ts))
        volume_signs.append(volume_sign)

        # Cumulative magnitude of volume change over the object lifetime
        volume_areaUnderCurve = np.nansum(volume_abs)
        volume_areaUnderCurves.append(volume_areaUnderCurve)

        # Peak volume change and the epoch at which it occurs
        volume_maxAbsChange  = np.nanmax(volume_abs)
        volume_tmaxAbsChange = np.nanargmax(volume_abs)
        volume_meanChange    = np.nanmean(volume_abs)
        volume_maxAbsChanges.append(volume_maxAbsChange)
        volume_tmaxAbsChanges.append(volume_tmaxAbsChange)
        volume_meanChanges.append(volume_meanChange)

        # First derivative of the volume time series
        volume_slope    = np.append(np.diff(volume_abs), 0)
        volume_maxSlope = np.nanmax(volume_slope)
        volume_tmaxSlope = np.nanargmax(volume_slope)
        volume_minSlope  = np.nanmin(volume_slope)
        volume_tminSlope = np.nanargmin(volume_slope)
        volume_meanSlope = np.nanmean(volume_slope)
        volume_maxSlopes.append(volume_maxSlope)
        volume_tmaxSlopes.append(volume_tmaxSlope)
        volume_minSlopes.append(volume_minSlope)
        volume_tminSlopes.append(volume_tminSlope)
        volume_meanSlopes.append(volume_meanSlope)

        # Second derivative of the volume time series
        volume_accs    = np.append(np.diff(volume_slope), 0)
        volume_maxAcc  = np.nanmax(volume_accs)
        volume_tmaxAcc = np.nanargmax(volume_accs)
        volume_minAcc  = np.nanmin(volume_accs)
        volume_tminAcc = np.nanargmin(volume_accs)
        volume_meanAcc = np.nanmean(volume_accs)
        volume_maxAccs.append(volume_maxAcc)
        volume_tmaxAccs.append(volume_tmaxAcc)
        volume_minAccs.append(volume_minAcc)
        volume_tminAccs.append(volume_tminAcc)
        volume_meanAccs.append(volume_meanAcc)

        # Acceleration of volume change at the epoch of peak absolute volume change
        volume_accAtMaxChange = volume_accs[volume_tmaxAbsChange]
        volume_accAtMaxChanges.append(volume_accAtMaxChange)

    # ------------------------------------------------------------------
    # Assemble all feature lists into a single DataFrame
    # ------------------------------------------------------------------
    features = [
        subset_ids, indicess, object_ids, seed_idxs, seeds, seeds_centered, seeds_abs,
        starts, ends, date_starts, date_ends,
        seed_signs, seed_areaUnderCurves, seed_maxAbsChanges,
        seed_tmaxAbsChanges, seed_meanChanges, seed_maxSlopes, seed_tmaxSlopes,
        seed_minSlopes, seed_tminSlopes, seed_meanSlopes,
        seed_maxAccs, seed_tmaxAccs, seed_minAccs, seed_tminAccs,
        seed_meanAccs, seed_accAtMaxChanges,
        volumes, durations, areas, meanLocXs, meanLocYs, seedLocXs, seedLocYs,
        volume_tss, volume_signs, volume_areaUnderCurves, volume_maxAbsChanges,
        volume_tmaxAbsChanges, volume_meanChanges,
        volume_maxSlopes, volume_tmaxSlopes, volume_minSlopes, volume_tminSlopes,
        volume_meanSlopes, volume_maxAccs, volume_tmaxAccs, volume_minAccs,
        volume_tminAccs, volume_meanAccs, volume_accAtMaxChanges, end_volumes,
    ]

    for column, feature in zip(columns, features):
        df_objects[column] = feature

    return df_objects


# ---------------------------------------------------------------------------
# Subset loading
# ---------------------------------------------------------------------------

def load_and_create_df_4dobcs(subset_path):
    """
    Load a py4dgeo SpatiotemporalAnalysis archive and compute object features.

    Parameters
    ----------
    subset_path : str
        Path to a py4dgeo .zip archive containing the spatiotemporal analysis.

    Returns
    -------
    df_objects : pd.DataFrame
        Feature DataFrame for all valid change objects in this subset.
    timestamps : np.ndarray
        Absolute timestamps (datetime) for every epoch in the subset.
    corepoints : np.ndarray, shape (n_corepoints, 3)
        XYZ coordinates of the corepoint cloud.
    distances : np.ndarray, shape (n_corepoints, n_epochs)
        Smoothed 4D distance array.
    """
    # Load the analysis (force=False reuses cached results if available)
    analysis   = py4dgeo.SpatiotemporalAnalysis(subset_path, force=False)
    objects    = analysis.objects
    print(subset_path, f': {len(objects)} objects')

    distances  = analysis.smoothed_distances
    corepoints = analysis.corepoints.cloud

    df_objects = compute_features(subset_path, analysis, distances, corepoints, objects)

    # Reconstruct absolute timestamps from the reference epoch and relative deltas
    timestamps = analysis.reference_epoch.timestamp + np.array(analysis.timedeltas)

    return df_objects, timestamps, corepoints, distances


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    directory = args.input

    # Iterate over all subset archives, sorted to ensure reproducible ordering
    for i, subset in enumerate(sorted(glob(os.path.join(directory, '*.zip')))):
        print(subset)

        df_objects_subset, timestamps_subset, corepoints, distances = load_and_create_df_4dobcs(
            os.path.join(directory, subset)
        )

        # Build up the combined DataFrame across all subsets
        if i == 0:
            df_objects = df_objects_subset
        else:
            df_objects = pd.concat((df_objects, df_objects_subset), ignore_index=True)

        # Export per-subset auxiliary arrays as NumPy files for downstream use.
        # Corepoints and distances are cast to float16 to reduce disk/memory footprint.
        stem = Path(subset).stem
        np.save(os.path.join(args.output, stem + '_timestamps.npy'),  timestamps_subset)
        np.save(os.path.join(args.output, stem + '_corepoints.npy'),  corepoints.astype(np.float16))
        np.save(os.path.join(args.output, stem + '_distances.npy'),   distances.astype(np.float16))

    # Persist the combined feature DataFrame as a pickle for efficient reloading
    df_objects.to_pickle(os.path.join(args.output, 'df_objects.pkl'))
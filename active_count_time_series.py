#!/usr/bin/env python
# coding: utf-8
"""
Visualise the temporal activity of selected 4D-OBC clusters alongside
environmental drivers.

For both deposition and erosion clusters this script produces a multi-panel
time series figure showing:
  - Upper panels: 24-hour rolling-mean environmental drivers (wind direction
    sine component, wind speed, significant wave height, peak wave period,
    and water level).
  - Lower panels: the number of simultaneously active objects in each selected
    cluster, computed as a cumulative event count.

The active-count time series is derived by representing every object as a
+1 event at its start date and a -1 event at its end date, then accumulating
these increments over the chosen time window.

Input:
    df_objects_grouped.pkl  — output of `grouping.py`, containing the
                              clustered 4D-OBC feature DataFrame.
    df_environment.pkl      — hourly environmental parameter DataFrame.

Output:
    <run_directory>/deposition_active_count_drivers_per_cluster_<start>_<stop>_selected_clusters.png
    <run_directory>/erosion_active_count_drivers_per_cluster_<start>_<stop>_selected_clusters.png

author: d.c.hulskemper@tudelft.nl
"""

import json
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use('seaborn-v0_8-darkgrid')


# ---------------------------------------------------------------------------
# Configuration: SOM run to visualise
# ---------------------------------------------------------------------------

som_directory = 'test_runs_som'
run_directory = '20260423_111212'
full_directory = os.path.join(som_directory, run_directory)

# Load the SOM run parameters persisted by grouping.py
with open(os.path.join(full_directory, run_directory + '.json'), 'r') as file:
    params_som = json.load(file)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

# Clustered 4D-OBC feature DataFrame (output of grouping.py)
df_objects = pd.read_pickle(os.path.join(full_directory, 'df_objects_grouped.pkl'))

# Hourly environmental parameter DataFrame
df_environment = pd.read_pickle(
    'df_environment.pkl'
)
df_environment = df_environment.drop(['station', 'YYYYMMDD', 'date'], axis=1)


# ---------------------------------------------------------------------------
# Environmental driver preprocessing
# ---------------------------------------------------------------------------

# Retain only the drivers used for comparison with cluster activity
df_environment = df_environment[['DD', 'FH', 'WH', 'h_1_3_td', 't_h_1_3']].copy()

# Convert wind speed from tenths of m/s to m/s
df_environment[['FH']] /= 10

# Wind direction of 0 (no wind) or 990 (variable) is not meaningful; replace with NaN
df_environment[(df_environment['DD'] == 0) | (df_environment['DD'] == 990)] = np.nan
df_environment.interpolate(method='linear', inplace=True)

# Rotate wind direction so that 0° aligns with the coastline normal
# (coastline is oriented at 28° from North at Noordwijk)
df_environment['DD'] -= 28.
direction_rad = np.deg2rad(df_environment['DD'])

# Decompose rotated direction into cross-shore and along-shore components:
#   sin_direction:  +1 = onshore, 0 = shore-parallel, -1 = offshore
#   cos_direction:  +1 = along-shore from N,  -1 = along-shore from S
df_environment['sin_direction'] = np.sin(direction_rad)
df_environment['cos_direction'] = np.cos(direction_rad)


# ---------------------------------------------------------------------------
# Helper: build active-count time series
# ---------------------------------------------------------------------------

def compute_active_counts(df_sign):
    """
    Compute the number of simultaneously active objects per cluster over time.

    Each object is represented as a +1 event on its start date and a -1 event
    on its end date. Accumulating these increments yields the active count at
    any point in time.

    Parameters
    ----------
    df_sign : pd.DataFrame
        Subset of df_objects for one sign class (erosion or deposition),
        containing columns: big_cluster, date_start, date_end.

    Returns
    -------
    active_counts : pd.DataFrame
        DatetimeIndex DataFrame where each column is a cluster ID and values
        are the number of active objects at that date.
    """
    df_sign = df_sign.copy()
    df_sign['only_date_start'] = df_sign['date_start'].dt.date
    df_sign['only_date_end']   = df_sign['date_end'].dt.date

    # Build a long-format events table: +1 at start, -1 at end of each object
    events = pd.concat([
        df_sign[['big_cluster', 'only_date_start']].rename(
            columns={'only_date_start': 'date'}).assign(change=1),
        df_sign[['big_cluster', 'only_date_end']].rename(
            columns={'only_date_end': 'date'}).assign(change=-1),
    ])

    # Sum all +1/-1 increments per cluster per day, then accumulate over time
    events_grouped = events.groupby(['big_cluster', 'date']).sum().reset_index()
    active_counts  = (events_grouped
                      .pivot(index='date', columns='big_cluster', values='change')
                      .fillna(0)
                      .cumsum())
    active_counts.index = pd.to_datetime(active_counts.index)
    return active_counts


# ---------------------------------------------------------------------------
# Helper: plot driver + active-count figure
# ---------------------------------------------------------------------------

def plot_active_count_figure(df_sign, selected_clusters, color_map,
                             cluster_prefix, start, stop, save_path):
    """
    Produce and save a multi-panel figure of environmental drivers and
    cluster active counts over a specified time window.

    The figure has five driver panels (fixed) followed by one panel per
    selected cluster, all sharing the same x-axis.

    Parameters
    ----------
    df_sign           : pd.DataFrame   Subset of df_objects for one sign class.
    selected_clusters : list of int    Cluster IDs to display in the lower panels.
    color_map         : Colormap       Colormap used for cluster-specific colours.
    cluster_prefix    : str            'D' for deposition, 'E' for erosion.
    start, stop       : str            ISO date strings defining the time window.
    save_path         : str            Full output file path.
    """
    active_counts = compute_active_counts(df_sign)

    n_panels = 5 + len(selected_clusters)
    fig, axs  = plt.subplots(n_panels, 1, figsize=(12, 7), sharex=True)

    env = df_environment.loc[start:stop]

    # --- Driver panels ---
    # Each driver is smoothed with a 24-hour rolling mean to suppress
    # tidal/intra-day variability and highlight storm-scale signals.

    axs[0].plot(env.index, env['sin_direction'].rolling(24, min_periods=1).mean(),
                c='blue', alpha=0.7)
    axs[0].set_ylim(-1., 1.)
    axs[0].set_ylabel(r'$\sin(\theta)$')  # Cross-shore wind component

    axs[1].plot(env.index, env['FH'].rolling(24, min_periods=1).mean(),
                c='blue', alpha=0.7)
    axs[1].set_ylabel(r'$u\ (m/s)$')  # Wind speed

    axs[2].plot(env.index, env['h_1_3_td'].rolling(24, min_periods=1).mean() / 100,
                c='blue', alpha=0.7)
    axs[2].set_ylabel(r'$H_s\ (m)$')  # Significant wave height (cm → m)

    axs[3].plot(env.index, env['t_h_1_3'].rolling(24, min_periods=1).mean(),
                c='blue', alpha=0.7)
    axs[3].set_ylabel(r'$T_p\ (s)$')  # Peak wave period

    axs[4].plot(env.index, env['WH'].rolling(24, min_periods=1).mean() / 100,
                c='blue', alpha=0.7)
    axs[4].set_ylim(-1.2, 1.2)
    axs[4].set_ylabel(r'$W_h\ (m)$')  # Water level (cm → m)

    for ax in axs[:5]:
        ax.grid(True, linestyle='--', alpha=0.7)

    # --- Cluster active-count panels ---
    for ax, cluster in zip(axs[5:], selected_clusters):
        series = active_counts.loc[start:stop].iloc[:, cluster]
        color  = color_map(cluster)
        ax.plot(series, c=color)
        ax.fill_between(series.index, series, color=color, alpha=0.5)
        ax.set_ylabel(f'{cluster_prefix}{cluster}')

    fig.align_ylabels(axs)

    # Tick every 10 days for a compact but readable x-axis
    axs[-1].xaxis.set_major_locator(mdates.DayLocator(interval=10))
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))
    fig.autofmt_xdate()

    fig.savefig(save_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Deposition clusters: active count vs drivers
# ---------------------------------------------------------------------------

_df_deposition = df_objects[df_objects.seed_sign == 1]
nr_dep_clusters = len(_df_deposition['big_cluster'].unique())
color_map_deposition = plt.get_cmap('tab20', nr_dep_clusters + 1)

# Clusters selected for display based on physical relevance / paper figures
selected_deposition_clusters = [1, 4, 7, 11]

start, stop = '2019-11-01', '2020-04-01'  # Winter storm season

plot_active_count_figure(
    df_sign=_df_deposition,
    selected_clusters=selected_deposition_clusters,
    color_map=color_map_deposition,
    cluster_prefix='D',
    start=start,
    stop=stop,
    save_path=os.path.join(
        full_directory,
        f'deposition_active_count_drivers_per_cluster_{start}_{stop}_selected_clusters.png',
    ),
)


# ---------------------------------------------------------------------------
# Erosion clusters: active count vs drivers
# ---------------------------------------------------------------------------

_df_erosion = df_objects[df_objects.seed_sign == -1]
nr_ero_clusters = len(_df_erosion['big_cluster'].unique())
color_map_erosion = plt.get_cmap('tab20', nr_ero_clusters + 1)

selected_erosion_clusters = [0, 2, 7, 8]

plot_active_count_figure(
    df_sign=_df_erosion,
    selected_clusters=selected_erosion_clusters,
    color_map=color_map_erosion,
    cluster_prefix='E',
    start=start,
    stop=stop,
    save_path=os.path.join(
        full_directory,
        f'erosion_active_count_drivers_per_cluster_{start}_{stop}_selected_clusters.png',
    ),
)

#!/usr/bin/env python
# coding: utf-8
"""
Reproduces the cold pool figures used in the paper. File numbers, thresholds,
and plot settings are set in SETTINGS.

Figures
-------
1. Ensemble-mean near-surface delta_theta_e with the ensemble-mean
   dbz_contour line at dbz_height_km, one figure per file in map_files;
   one panel per microphysics x event type.
2. Violins of time-averaged cold pool area: 2M vs 3M (tor and nt pooled),
   and tor vs nt within each scheme.

Method (per member)
-------------------
* theta_e on the lowest model level, from th, prs, qv (MetPy).
* delta_theta_e = theta_e - reference, where the reference is the
  area-weighted domain mean of near-surface theta_e in initial_file (t = 0).
* Cold pool area at threshold T: total area of cells with delta_theta_e <= T,
  using exact stretched-grid cell areas from the face coordinates (xf, yf).
* Time-averaged area: mean over files file_start to file_end.

Any missing file, variable, or non-finite value raises an error, so no member
or timestep is silently dropped.

Outputs
-------
csv_dir/<member>_cold_pool_timeseries.csv  area at each threshold, per file
csv_dir/time_averaged_areas.csv            the values shown in the violins
plot_dir/composites/*.png                  the paper figures
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import metpy.calc as mpcalc
from metpy.units import units
import numpy as np
import pandas as pd
import xarray as xr

# ============================================================================
# SETTINGS
# ============================================================================
cm1outDir_template = '/scratch/negishi/msiers/coffer_cm1_nssl{}_{}_n{:02d}/'
file_template = 'cm1out_{:06d}.nc'
csv_dir = "cold_pool_analysis123/csvs"
plot_dir = "cold_pool_analysis123/plots"
composite_dir = os.path.join(plot_dir, "composites")

initial_file = 1              # initial state, used for the theta_e reference
file_start = 45               # first output file in the analysis window
file_end = 120                # last output file in the analysis window
map_files = [60, 90, 120]     # output files shown in the composite maps

area_thresholds = [-2.0, -4.0, -6.0, -8.0]   # K, used in the violin plots
dbz_height_km = 0.1
dbz_contour = 10

# Composite map shading: bin edges (K) and colors, darkest (<= -8 K) to
# lightest (-2 to -1 K). Cells warmer than -1 K are left blank.
map_levels = [-100, -8, -7, -6, -5, -4, -3, -2, -1]
map_colors = ['#003366', '#0055aa', '#0077cc', '#3399ff',
              '#66b3ff', '#99ccff', '#cce6ff', '#e6f2ff']

# Violins. Scheme colors match the ZDR/TLV figures. Event markers are used in
# the pooled 2M vs 3M figure only; the triangle is larger so both read equally.
scheme_colors = ['#2E86AB', '#E63946']          # 2M, 3M
event_colors = ['#9467bd', '#ff7f0e']           # tornadic, non-tornadic
event_markers = {'torV2': ('o', 46), 'ntV2': ('^', 60)}   # (marker, size)
event_labels = {'torV2': 'Tornadic', 'ntV2': 'Non-tornadic'}
violin_dpi = 300

microphysics_types = ['2m', '3m']
event_types = ['torV2', 'ntV2']
member_numbers = range(15)    # n00 to n14

# ============================================================================
# DATA HELPERS
# ============================================================================

def open_output_file(ensemble_dir, file_num):
    """Open one CM1 output file, failing loudly if it does not exist."""
    path = os.path.join(ensemble_dir, file_template.format(file_num))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing CM1 output file: {path}")
    return xr.open_dataset(path)


def read_level(ds, name, lev, shape):
    """Read one model level of a 3D field as a 2D (ny, nx) array."""
    field = ds[name].isel(zh=lev).values.squeeze()
    if field.shape != shape:
        raise ValueError(f"{name} has shape {field.shape}, expected {shape}")
    return field


def calculate_cell_areas(ds, xh, yh):
    """Exact cell areas (km^2) on the stretched grid: np.diff(xf) x np.diff(yf)."""
    for coord in ('xf', 'yf'):
        if coord not in ds.variables:
            raise KeyError(f"Face coordinate '{coord}' not found in output")

    dx = np.diff(ds['xf'].values)
    dy = np.diff(ds['yf'].values)
    if len(dx) != len(xh) or len(dy) != len(yh):
        raise ValueError(f"Face/center length mismatch: "
                         f"dx={len(dx)} vs xh={len(xh)}, dy={len(dy)} vs yh={len(yh)}")

    DX, DY = np.meshgrid(dx, dy)
    return DX * DY


def calculate_theta_e(th, prs, qv):
    """
    Equivalent potential temperature (K) from CM1 variables.
    th: potential temperature (K), prs: pressure (Pa), qv: mixing ratio (kg/kg)
    """
    if np.any(th <= 0) or np.any(prs <= 0) or np.any(qv < 0):
        raise ValueError("Invalid input: th and prs must be positive; qv must be non-negative")

    temperature = mpcalc.temperature_from_potential_temperature(
        prs * units.Pa, th * units.K)
    relative_humidity = mpcalc.relative_humidity_from_mixing_ratio(
        prs * units.Pa, temperature, qv * units('kg/kg'))
    dewpoint = mpcalc.dewpoint_from_relative_humidity(
        temperature, relative_humidity)
    theta_e = mpcalc.equivalent_potential_temperature(
        prs * units.Pa, temperature, dewpoint).magnitude

    n_bad = np.sum(~np.isfinite(theta_e))
    if n_bad > 0:
        raise ValueError(f"{n_bad} non-finite theta_e values")
    return theta_e


def surface_theta_e(ds, lev, shape):
    """theta_e on the lowest model level."""
    return calculate_theta_e(read_level(ds, 'th', lev, shape),
                             read_level(ds, 'prs', lev, shape),
                             read_level(ds, 'qv', lev, shape))

# ============================================================================
# PER-MEMBER PROCESSING
# ============================================================================

def process_member(micro_type, event_type, member):
    """Cold pool area time series for one member, plus the map_files fields
    (delta_theta_e, dBZ) for the composite maps."""
    ensemble_name = f'{micro_type}_{event_type}_n{member:02d}'
    ensemble_dir = cm1outDir_template.format(micro_type, event_type, member)

    # --- Grid, levels, and reference state from the initial file ---
    ds = open_output_file(ensemble_dir, initial_file)
    for var in ['th', 'prs', 'qv', 'zh', 'xh', 'yh']:
        if var not in ds.variables:
            raise KeyError(f"{ensemble_name}: variable '{var}' not found")

    zh = ds['zh'].values.squeeze()
    if zh.ndim != 1:
        raise ValueError(f"Expected 1D zh, got shape {zh.shape}")
    xh = ds['xh'].values
    yh = ds['yh'].values
    shape = (len(yh), len(xh))

    lev_sfc = int(np.abs(zh).argmin())                   # lowest model level
    lev_dbz = int(np.abs(zh - dbz_height_km).argmin())   # level nearest 0.1 km

    cell_areas = calculate_cell_areas(ds, xh, yh)
    the_initial = surface_theta_e(ds, lev_sfc, shape)
    initial_ref = np.average(the_initial, weights=cell_areas)
    ds.close()

    # --- Analysis window ---
    rows = []
    map_fields = {}
    for t in range(file_start, file_end + 1):
        ds = open_output_file(ensemble_dir, t)
        the_2d = surface_theta_e(ds, lev_sfc, shape)
        dbz_2d = read_level(ds, 'dbz', lev_dbz, shape) if t in map_files else None
        ds.close()

        delta_the = the_2d - initial_ref   # negative = lower theta_e than initial

        row = {"timestep": t}
        for thresh in area_thresholds:
            mask = delta_the <= thresh
            row[f"area_{int(thresh)}K"] = np.sum(mask * cell_areas)
        rows.append(row)

        if t in map_files:
            map_fields[t] = {'delta_the': delta_the, 'dbz': dbz_2d}

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(csv_dir, f"{ensemble_name}_cold_pool_timeseries.csv"),
              index=False)

    return {'df': df, 'map_fields': map_fields, 'xh': xh, 'yh': yh}

# ============================================================================
# FIGURES
# ============================================================================

def plot_composite_maps(all_results):
    """Ensemble-mean delta_theta_e with ensemble-mean 10 dBZ contour."""
    legend_elements = [Patch(facecolor=color, edgecolor='black', label=f'{label}K')
                       for color, label in zip(reversed(map_colors),
                                               [-1, -2, -3, -4, -5, -6, -7, -8])]

    for t in map_files:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12), sharex=True, sharey=True,
                                 gridspec_kw={'hspace': 0, 'wspace': 0})
        panels = [(m, e) for m in microphysics_types for e in event_types]

        for ax, (micro_type, event_type) in zip(axes.flatten(), panels):
            keys = [(micro_type, event_type, m) for m in member_numbers]

            xh = all_results[keys[0]]['xh']
            yh = all_results[keys[0]]['yh']
            for key in keys[1:]:
                if not (np.array_equal(all_results[key]['xh'], xh)
                        and np.array_equal(all_results[key]['yh'], yh)):
                    raise ValueError(f"Grid mismatch in {key}")

            delta_the_mean = np.mean([all_results[k]['map_fields'][t]['delta_the']
                                      for k in keys], axis=0)
            dbz_mean = np.mean([all_results[k]['map_fields'][t]['dbz']
                                for k in keys], axis=0)

            masked = np.ma.masked_where(delta_the_mean > -1.0, delta_the_mean)
            ax.contourf(xh, yh, masked, levels=map_levels, colors=map_colors,
                        extend='neither')
            ax.contour(xh, yh, dbz_mean, levels=[dbz_contour], colors=['black'],
                       linewidths=2, linestyles='solid', alpha=0.8)

            ax.set_xlabel('X (km)', fontsize=10)
            ax.set_ylabel('Y (km)', fontsize=10)
            ax.set_title(f"{micro_type}_{event_type} (n={len(keys)})",
                         fontsize=12, fontweight='bold')
            ax.set_aspect('equal')

        fig.suptitle('Ensemble-Mean Cold Pool Structure', fontsize=16, fontweight='bold')
        fig.legend(handles=legend_elements, loc='upper center',
                   bbox_to_anchor=(0.5, 0.02), ncol=8, fontsize=10)
        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        plt.savefig(os.path.join(composite_dir, f"composite_spatial_t{t:03d}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()


def plot_violins(avg_df, group_a, group_b, colors, suptitle, filename,
                 y_tops, mark_events=False):
    """
    One 2x2 violin figure (one panel per threshold) comparing two groups of
    members. Each group is (label, boolean mask over avg_df rows). Each panel's
    y-axis runs from 0 to y_tops[column], shared across figures. If mark_events,
    member dots use event_markers (tornadic vs non-tornadic).
    """
    groups = [group_a, group_b]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, thresh in zip(axes.flatten(), area_thresholds):
        col = f"avg_area_{int(thresh)}K"

        # Fixed-seed horizontal jitter, the same in every panel
        np.random.seed(42)
        ticklabels = []
        for x, ((label, mask), c) in enumerate(zip(groups, colors)):
            vals = avg_df.loc[mask, col].to_numpy(dtype=float)
            events = avg_df.loc[mask, 'event_type'].to_numpy()
            xj = np.random.normal(x, 0.04, size=len(vals))

            parts = ax.violinplot([vals], positions=[x], widths=0.65, showmeans=False,
                                  showmedians=False, showextrema=False)
            for body in parts['bodies']:
                body.set_facecolor(c)
                body.set_alpha(0.25)
                body.set_edgecolor(c)
                body.set_linewidth(1.5)
            ax.hlines(np.median(vals), x - 0.24, x + 0.24, color=c,
                      linewidth=2.5, zorder=4)

            # Individual members
            styles = event_markers.items() if mark_events else [(None, ('o', 46))]
            for ev, (marker, size) in styles:
                sel = events == ev if ev else np.ones(len(vals), dtype=bool)
                ax.scatter(xj[sel], vals[sel], s=size, marker=marker, color=c,
                           alpha=0.85, edgecolors='white', linewidths=0.9, zorder=5)
            ticklabels.append(f'{label}\n(n={len(vals)})')

        ax.set_xticks([0, 1])
        ax.set_xticklabels(ticklabels, fontsize=11, fontweight='bold')
        ax.set_ylim(0, y_tops[col])
        ax.set_ylabel('Time-Averaged Area (km²)', fontsize=11, fontweight='bold')
        ax.set_title(f'Δθ_e ≤ {int(thresh)}K', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax.set_axisbelow(True)

    if mark_events:
        handles = [Line2D([], [], marker=marker, linestyle='', color='0.35',
                          markersize=1.15 * np.sqrt(size), markeredgecolor='white',
                          label=event_labels[ev])
                   for ev, (marker, size) in event_markers.items()]
        fig.legend(handles=handles, loc='upper right', fontsize=11, frameon=False)

    fig.suptitle(suptitle, fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(composite_dir, filename), dpi=violin_dpi, bbox_inches='tight')
    plt.close()

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(composite_dir, exist_ok=True)

    # --- Process every member ---
    all_results = {}
    for micro_type in microphysics_types:
        for event_type in event_types:
            for member in member_numbers:
                print(f"Processing {micro_type}_{event_type}_n{member:02d}")
                all_results[(micro_type, event_type, member)] = \
                    process_member(micro_type, event_type, member)

    # --- Time-averaged areas (the values plotted in the violins) ---
    avg_rows = []
    for (micro_type, event_type, member), result in all_results.items():
        row = {'micro_type': micro_type, 'event_type': event_type,
               'member': f'n{member:02d}'}
        for thresh in area_thresholds:
            row[f"avg_area_{int(thresh)}K"] = result['df'][f"area_{int(thresh)}K"].mean()
        avg_rows.append(row)
    avg_df = pd.DataFrame(avg_rows)
    avg_df.to_csv(os.path.join(csv_dir, "time_averaged_areas.csv"), index=False)

    # --- Figures ---
    print("Creating composite maps")
    plot_composite_maps(all_results)

    print("Creating violin plots")
    is_2m = avg_df['micro_type'] == '2m'
    is_3m = avg_df['micro_type'] == '3m'
    is_tor = avg_df['event_type'] == 'torV2'
    is_nt = avg_df['event_type'] == 'ntV2'

    # Shared y-axis top per threshold: highest member value + 5% headroom
    y_tops = {f"avg_area_{int(t)}K": 1.05 * avg_df[f"avg_area_{int(t)}K"].max()
              for t in area_thresholds}

    plot_violins(avg_df, ('2-moment', is_2m), ('3-moment', is_3m),
                 scheme_colors, '2-moment vs 3-moment',
                 "violinplot_2m_vs_3m.png", y_tops, mark_events=True)
    plot_violins(avg_df, ('Tornadic', is_2m & is_tor), ('Non-Tornadic', is_2m & is_nt),
                 event_colors, '2-moment: Tornadic vs Non-Tornadic',
                 "violinplot_2m_tor_vs_nt.png", y_tops)
    plot_violins(avg_df, ('Tornadic', is_3m & is_tor), ('Non-Tornadic', is_3m & is_nt),
                 event_colors, '3-moment: Tornadic vs Non-Tornadic',
                 "violinplot_3m_tor_vs_nt.png", y_tops)

    print(f"Done. CSVs in {csv_dir}/, figures in {composite_dir}/")

#!/usr/bin/env python3
"""
3D ZDR column renders around TLV genesis, colored by vertical velocity.

One figure per qualifying tornado-like vortex (TLV) in each CM1 ensemble
member: 3D panels, one per minute from 6 min before to 6 min after genesis.
Each panel shows the voxels of every persistent, non-excluded ZDR column track
(see MIN_CONSECUTIVE_FRAMES, EXCLUDE_ZDR_TRACKS), colored by CM1 winterp, over
CR-SIM lowest-level reflectivity contours and each column's floor footprint.

Inputs (per member, found under BASE_DIR by discover_runs()):
  zdr_simplified_analysisVOXELF_{scheme}_{event}_{member}/
      detections_{run_id}.csv    ZDR column detections (one row per track per frame)
      column_masks_{run_id}.nc   3D ZDR column track-ID mask, dims (time, zh, yh, xh)
  tlv_analysis_094_{scheme}_{event}_{member}/
      tlv_detections.csv         TLV detections
  coffer_cm1_nssl{scheme}_{event}_{member}/
      cm1out_NNNNNN.nc  (or cm1out_NNNNNN_reduced.nc)   CM1 output, needs winterp
      crsim/out/crsimout_NNNNNN.nc                       CR-SIM output, needs Zhh

  where run_id = {scheme}_{event}_{member}, e.g. 2m_torV2_n07.
  Edit discover_runs() if your folders are named differently.

Output:
  {OUTPUT_DIR}/{run_id}_TLV{tlv_id}_winterp.png   one figure per qualifying TLV

Requirements: numpy, pandas, xarray (with netCDF4), matplotlib >= 3.6

Morgan Siers
"""

import os
import re
import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm as mpl_cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the '3d' projection on older matplotlib)

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)


# ════════════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════════════

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR   = '/scratch/negishi/msiers'
OUTPUT_DIR = 'zdr_genesis_VOXELF094'      # created automatically

# ── Members to process ────────────────────────────────────────────────
# None = every member under BASE_DIR; otherwise one run_id (e.g. '3m_torV2_n02')
# or a list of them.
MEMBER_FILTER = None

# ── Track and TLV qualification ───────────────────────────────────────
# Plot a ZDR column track only if it has at least this many consecutive
# frames anywhere in the full run.
MIN_CONSECUTIVE_FRAMES = 3

# A TLV qualifies if it has at least this many consecutive frames (1 frame = 1 min).
MIN_TLV_DURATION = 5

# Eligibility gate: skip a qualifying TLV unless some ZDR track has this many
# consecutive frames INSIDE the genesis window. Keeps the TLV set identical to
# the rate-of-change comparison analysis.
ELIGIBILITY_MIN_CONSECUTIVE_FRAMES = 3

# ── Genesis window ────────────────────────────────────────────────────
# Minutes before/after genesis. The comparison analysis plots ±5 but uses the
# ±6 frames for centered derivatives at the ±5 endpoints; ±6 is shown so those
# frames can be inspected.
PRE_GENESIS_WINDOW  = 6
POST_GENESIS_WINDOW = 6

# ── Optional ZDR track exclusions ─────────────────────────────────────
# {(run_id, tlv_track_id): {ZDR track IDs}}; IDs are the T-labels on the panels.
# Removes those tracks from that one TLV's figure and eligibility gate; other
# TLVs still show them, and they still count toward axis limits.
# Empty = plot every qualifying track.
#
# Example:  EXCLUDE_ZDR_TRACKS = {('2m_torV2_n07', 1): {10},
#                                 ('3m_torV2_n06', 2): {9}}
EXCLUDE_ZDR_TRACKS = {}

# ── Plot settings ─────────────────────────────────────────────────────
AXIS_PADDING_KM  = 2.0    # padding around the ZDR columns when setting axis limits
FLOOR_PADDING_KM = 6.0    # extra padding for the reflectivity floor
VIEW_ELEV = 25            # 3D view elevation angle (deg)
VIEW_AZIM = -60           # 3D view azimuth angle (deg)
DPI = 200

W_CMAP  = 'RdBu_r'
W_VMIN  = -35
W_VMAX  = 35
W_LABEL = 'w (m/s)'
W_TITLE = 'Vertical Velocity'

# Floor reflectivity colormap. Viridis matches the paper figure: its script
# asked for Py-ART's 'pyart_HomeyerRainbow', which without `import pyart`
# always fell back to viridis.
FLOOR_CMAP = 'viridis'


# ════════════════════════════════════════════════════════════════════════
# Small helpers
# ════════════════════════════════════════════════════════════════════════

def longest_consecutive_run(frames):
    """Length of the longest run of consecutive frame numbers.

    Example: [10, 11, 12, 18, 19] -> 3 (frames 10-12)
    """
    frames = sorted(frames)
    if len(frames) == 0:
        return 0
    max_run = current_run = 1
    for prev, this in zip(frames[:-1], frames[1:]):
        if this == prev + 1:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run


def ensure_km_coords(ds):
    """Return the dataset with xh/yh/zh in km (converts from m if needed)."""
    needs_conversion = any(
        c in ds.coords and ds[c].values.size and np.nanmax(ds[c].values) > 1000.0
        for c in ('xh', 'yh', 'zh'))
    if not needs_conversion:
        return ds
    ds2 = ds.copy()
    for c in ('xh', 'yh', 'zh'):
        if c in ds2.coords:
            vals = ds2[c].values
            if vals.size and np.nanmax(vals) > 1000.0:
                ds2 = ds2.assign_coords({c: ds2[c] / 1000.0})
    return ds2


# ════════════════════════════════════════════════════════════════════════
# Grid matching
# ════════════════════════════════════════════════════════════════════════
# The mask may sit on a reduced grid inside a larger CM1 grid. These functions
# find where, by exact coordinate matching, so w can be cut to match.

def verify_grids_match_exactly(ds, ref_zh, ref_yh, ref_xh, file_type='CM1',
                               verbose=True):
    """Find where the mask grid sits in ds.

    Per axis, ds must equal the mask grid or contain it as a contiguous piece
    (coordinates within 1e-9 km); anything else raises. verbose=False hides
    the per-axis report.

    Returns {'zh_offset', 'yh_offset', 'xh_offset'}.
    """
    ds_km = ensure_km_coords(ds)
    offsets = {}

    for coord, ref_vals in [('zh', ref_zh), ('yh', ref_yh), ('xh', ref_xh)]:
        if coord not in ds_km.coords:
            raise RuntimeError(f"{file_type} file is missing coordinate '{coord}'.")

        ds_vals = ds_km[coord].values
        n_ref, n_ds = len(ref_vals), len(ds_vals)

        # Case 1: exact match
        if n_ds == n_ref:
            if not np.allclose(ds_vals, ref_vals, atol=1e-9, rtol=0.0):
                i = np.where(np.abs(ds_vals - ref_vals) > 1e-9)[0][0]
                raise RuntimeError(
                    f'{file_type} {coord}: same length ({n_ds}) as the mask but '
                    f'values differ; first mismatch at index {i}: '
                    f'{ds_vals[i]:.9f} vs {ref_vals[i]:.9f} km')
            offsets[f'{coord}_offset'] = 0
            if verbose:
                print(f'    {file_type} {coord}: {n_ds} points, exact match with mask')
            continue

        if n_ds < n_ref:
            raise RuntimeError(
                f'{file_type} {coord}: grid ({n_ds} points) is smaller than '
                f'the mask grid ({n_ref} points).')

        # Case 2: subset, search every starting position (origin first)
        first_match = None
        for offset in range(n_ds - n_ref + 1):
            if np.allclose(ds_vals[offset:offset + n_ref], ref_vals, atol=1e-9, rtol=0.0):
                first_match = offset
                break
        if first_match is None:
            raise RuntimeError(
                f'{file_type} {coord}: mask coordinates ({n_ref} points) do not '
                f'match any contiguous piece of the {n_ds}-point grid.')
        offsets[f'{coord}_offset'] = first_match
        if verbose:
            print(f'    {file_type} {coord}: {n_ds} points, mask matches '
                  f'[{first_match}:{first_match + n_ref}]')

    return offsets


def subset_to_ref_grid(field_3d, ref_zh, ref_yh, ref_xh, grid_offsets):
    """Cut a (z, y, x) field to the mask grid, using this file's offsets from
    verify_grids_match_exactly()."""
    nz, ny, nx = len(ref_zh), len(ref_yh), len(ref_xh)
    z0 = grid_offsets['zh_offset']
    y0 = grid_offsets['yh_offset']
    x0 = grid_offsets['xh_offset']
    return field_3d[z0:z0 + nz, y0:y0 + ny, x0:x0 + nx]


# ════════════════════════════════════════════════════════════════════════
# Loading w and the reflectivity floor
# ════════════════════════════════════════════════════════════════════════

def _copy_coords_from(crsim_ds, cm1_path):
    """Give CR-SIM the CM1 xh/yh/zh coordinates wherever the sizes match.
    Returns (dataset, whether any coordinate was assigned)."""
    assigned = False
    with xr.open_dataset(cm1_path) as cm1_tmp:
        for c in ('xh', 'yh', 'zh'):
            if c in cm1_tmp.coords and c in crsim_ds.dims:
                if cm1_tmp[c].size == crsim_ds.sizes[c]:
                    crsim_ds = crsim_ds.assign_coords({c: cm1_tmp[c].values})
                    assigned = True
    return crsim_ds, assigned


def load_crsim_floor_dbz(crsim_path, cm1_path, reduced_path, file_idx,
                         ref_zh, ref_yh, ref_xh, grid):
    """Return CR-SIM Zhh at the lowest model level as (y, x).

    CR-SIM has no coordinates, so they are borrowed from the CM1 file, or else
    the reduced file (which is on the CR-SIM grid). Every file must match the
    mask grid or start at its origin, because the floor is placed by grid
    index. Check details print for a member's first file only.
    """
    crsim_ds = xr.open_dataset(crsim_path)
    try:
        try:
            crsim_ds = crsim_ds.rename_dims({'nx': 'xh', 'ny': 'yh', 'nz': 'zh'})
        except ValueError:
            pass  # dimensions already named xh/yh/zh

        if cm1_path is not None:
            crsim_ds, assigned = _copy_coords_from(crsim_ds, cm1_path)
            if not assigned and os.path.exists(reduced_path):
                crsim_ds, _ = _copy_coords_from(crsim_ds, reduced_path)
        crsim_ds = ensure_km_coords(crsim_ds)

        verbose = not grid['crsim_reported']
        if verbose:
            print(f'\n      CR-SIM grid check (frame {file_idx}):')
        try:
            if all(c in crsim_ds.coords for c in ('zh', 'yh', 'xh')):
                offsets = verify_grids_match_exactly(
                    crsim_ds, ref_zh, ref_yh, ref_xh, file_type='CR-SIM',
                    verbose=verbose)
                if any(offsets.values()):
                    raise RuntimeError(
                        f'CR-SIM grid must match the mask grid or start at its '
                        f'origin, but it is offset from it: {offsets}')
            else:
                sizes = tuple(crsim_ds.sizes.get(d) for d in ('zh', 'yh', 'xh'))
                if sizes != (len(ref_zh), len(ref_yh), len(ref_xh)):
                    raise RuntimeError(
                        f'CR-SIM dimensions {sizes} do not match the mask grid '
                        f'{(len(ref_zh), len(ref_yh), len(ref_xh))}.')
                if verbose:
                    print('    CR-SIM has no coordinates, but its dimensions match the mask grid')
        except RuntimeError as e:   # name the file: later checks print no header
            raise RuntimeError(f'{os.path.basename(crsim_path)}: {e}') from None
        if verbose:
            print('    CR-SIM grid OK\n')
            grid['crsim_reported'] = True

        if 'Zhh' not in crsim_ds:
            return None
        try:
            return crsim_ds['Zhh'].transpose('zh', 'yh', 'xh').values[0, :, :]
        except ValueError:
            return crsim_ds['Zhh'].values[0, :, :]
    finally:
        crsim_ds.close()


def load_cm1_w(cm1_path, file_idx, ref_zh, ref_yh, ref_xh, grid):
    """Return CM1 winterp as (z, y, x) on the mask grid, or None if missing.

    Each file is grid-checked and cut with its own offsets, because a member
    can mix full and reduced files on different grids. Check details print
    for a member's first file only.
    """
    cm1_ds = xr.open_dataset(cm1_path)
    try:
        cm1_km = ensure_km_coords(cm1_ds)

        verbose = not grid['cm1_reported']
        if verbose:
            print(f'\n      CM1 grid check (frame {file_idx}, {os.path.basename(cm1_path)}):')
        try:
            offsets = verify_grids_match_exactly(
                cm1_km, ref_zh, ref_yh, ref_xh, file_type='CM1', verbose=verbose)
        except RuntimeError as e:   # name the file: later checks print no header
            raise RuntimeError(f'{os.path.basename(cm1_path)}: {e}') from None
        if verbose:
            print('    CM1 grid OK ('
                  + ('offset indexing' if any(offsets.values()) else 'direct indexing')
                  + ')\n')
            grid['cm1_reported'] = True

        if 'winterp' not in cm1_km:
            print(f'      ⚠ winterp not found in {os.path.basename(cm1_path)}; '
                  f'columns at frame {file_idx} will be drawn uncolored')
            return None
        w = cm1_km['winterp']
        if 'time' in w.dims:
            w = w.isel(time=0)
        try:
            arr = w.transpose('zh', 'yh', 'xh').values
        except ValueError:
            arr = w.values
        return subset_to_ref_grid(arr, ref_zh, ref_yh, ref_xh, offsets)
    finally:
        cm1_ds.close()


def preload_window_fields(window_indices, cm1_dir, ref_zh, ref_yh, ref_xh, grid):
    """Load w and floor reflectivity for every frame in the window.

    Returns {file_idx: {'winterp': (z, y, x) array or None,
                        'dbz_surface': (y, x) array or None}}

    `grid` = {'cm1_reported': bool, 'crsim_reported': bool}, shared across a
    member's TLVs, records whether check details have printed yet. The checks
    themselves run on every file.
    """
    frame_cache = {}
    for file_idx in window_indices:
        entry = {'winterp': None, 'dbz_surface': None}

        crsim_path   = os.path.join(cm1_dir, 'crsim', 'out', f'crsimout_{file_idx:06d}.nc')
        full_path    = os.path.join(cm1_dir, f'cm1out_{file_idx:06d}.nc')
        reduced_path = os.path.join(cm1_dir, f'cm1out_{file_idx:06d}_reduced.nc')

        # Full CM1 file preferred, reduced file as fallback
        if os.path.exists(full_path):
            cm1_path = full_path
        elif os.path.exists(reduced_path):
            cm1_path = reduced_path
        else:
            cm1_path = None

        if os.path.exists(crsim_path):
            entry['dbz_surface'] = load_crsim_floor_dbz(
                crsim_path, cm1_path, reduced_path, file_idx,
                ref_zh, ref_yh, ref_xh, grid)

        if cm1_path is not None:
            entry['winterp'] = load_cm1_w(
                cm1_path, file_idx, ref_zh, ref_yh, ref_xh, grid)

        frame_cache[file_idx] = entry
    return frame_cache


# ════════════════════════════════════════════════════════════════════════
# Finding runs and selecting tracks
# ════════════════════════════════════════════════════════════════════════

def discover_runs(base_dir, member_filter=None):
    """Find every member that has ZDR detections, a column mask, TLV
    detections, and a CM1 directory."""
    base_path = Path(base_dir)
    if isinstance(member_filter, str):
        member_filter = {member_filter}
    elif member_filter is not None:
        member_filter = set(member_filter)

    runs = []
    zdr_pattern = re.compile(r'zdr_simplified_analysisVOXELF_(\d+m)_(\w+)_(n\d+)')
    for zdr_folder in base_path.glob('zdr_simplified_analysisVOXELF_*'):
        if not zdr_folder.is_dir():
            continue
        match = zdr_pattern.search(zdr_folder.name)
        if not match:
            continue
        scheme, event, member = match.groups()
        run_id = f'{scheme}_{event}_{member}'
        if member_filter and run_id not in member_filter:
            continue

        tlv_folder = base_path / f'tlv_analysis_094_{scheme}_{event}_{member}'
        cm1_dir    = base_path / f'coffer_cm1_nssl{scheme}_{event}_{member}'
        tlv_csv = tlv_folder / 'tlv_detections.csv'
        zdr_csv = zdr_folder / f'detections_{run_id}.csv'
        mask_nc = zdr_folder / f'column_masks_{run_id}.nc'

        missing = [name for name, path in [('TLV CSV', tlv_csv), ('ZDR CSV', zdr_csv),
                                           ('column mask NC', mask_nc),
                                           ('CM1 directory', cm1_dir)]
                   if not path.exists()]
        if missing:
            print(f'  Skipping {run_id}: missing {", ".join(missing)}')
            continue

        runs.append({
            'scheme': scheme, 'event': event, 'member': member, 'run_id': run_id,
            'tlv_path': tlv_csv, 'zdr_path': zdr_csv,
            'mask_path': mask_nc, 'cm1_dir': str(cm1_dir),
        })
    runs.sort(key=lambda r: (r['scheme'], r['event'], r['member']))
    return runs


def filter_zdr_by_persistence(zdr_df, min_consecutive):
    """Keep only ZDR tracks detected in >= min_consecutive consecutive frames."""
    valid_tracks = [track_id for track_id, group in zdr_df.groupby('track_id')
                    if longest_consecutive_run(group['file_index'].values) >= min_consecutive]
    filtered = zdr_df[zdr_df['track_id'].isin(valid_tracks)].copy()
    print(f'  ZDR persistence filter: {len(valid_tracks)} tracks '
          f'({len(filtered)} detections) with ≥{min_consecutive} consecutive frames')
    return filtered


def has_eligible_track(window_zdr, min_consecutive):
    """True if any ZDR track has >= min_consecutive consecutive frames in the window."""
    return any(longest_consecutive_run(group['file_index'].values) >= min_consecutive
               for _, group in window_zdr.groupby('track_id'))


def compute_window_axis_limits(mask_ds, window_indices, valid_track_ids, padding_km):
    """Bounding box (x_min, x_max, y_min, y_max, z_min, z_max) in km around
    every voxel of the given tracks across the window, plus padding."""
    idx_to_frame = {int(v): i for i, v in enumerate(mask_ds['time'].values)}
    zh, yh, xh = mask_ds['zh'].values, mask_ds['yh'].values, mask_ds['xh'].values
    valid_set = set(int(v) for v in valid_track_ids)

    all_x, all_y, all_z = [], [], []
    for file_idx in window_indices:   # every index is in the mask (see process_member)
        mask_3d = mask_ds['track_id'].isel(time=idx_to_frame[file_idx]).values
        selected = np.isin(mask_3d, list(valid_set)) & (mask_3d > 0)
        if not np.any(selected):
            continue
        z_idx, y_idx, x_idx = np.where(selected)
        all_x.extend(xh[x_idx]); all_y.extend(yh[y_idx]); all_z.extend(zh[z_idx])

    if len(all_x) == 0:
        return (xh.min(), xh.max(), yh.min(), yh.max(), 0.0, 8.0)
    return (min(all_x) - padding_km, max(all_x) + padding_km,
            min(all_y) - padding_km, max(all_y) + padding_km,
            max(0.0, min(all_z) - padding_km), max(all_z) + padding_km)


# ════════════════════════════════════════════════════════════════════════
# The figure
# ════════════════════════════════════════════════════════════════════════

def plot_genesis_3d_panels(mask_ds, window_indices, genesis_file_idx,
                           track_selection, frame_cache,
                           run_id, tlv_track_id, axis_limits, output_dir):
    """One 5x3 figure of 3D panels (one per frame), ZDR column voxels colored by w."""
    idx_to_frame = {int(v): i for i, v in enumerate(mask_ds['time'].values)}
    zh, yh, xh = mask_ds['zh'].values, mask_ds['yh'].values, mask_ds['xh'].values
    x_min, x_max, y_min, y_max, z_min, z_max = axis_limits

    fig = plt.figure(figsize=(22, 32), dpi=DPI)   # 5x3 grid holds the 13 frames of +/-6 min
    fig.patch.set_facecolor('white')
    cmap_dbz = plt.colormaps.get_cmap(FLOOR_CMAP)
    cmap_w = plt.colormaps.get_cmap(W_CMAP)
    norm_w = Normalize(vmin=W_VMIN, vmax=W_VMAX)

    for panel_idx, file_idx in enumerate(window_indices):
        rel_time = file_idx - genesis_file_idx
        ax = fig.add_subplot(5, 3, panel_idx + 1, projection='3d')

        # ── Voxels of the selected ZDR column tracks at this frame ──
        mask_3d = mask_ds['track_id'].isel(time=idx_to_frame[file_idx]).values

        selected_ids = track_selection.get(file_idx, [])
        if len(selected_ids) > 0 and np.any(mask_3d > 0):
            selected_mask = np.isin(mask_3d, selected_ids) & (mask_3d > 0)
            z_idx, y_idx, x_idx = np.where(selected_mask)
            track_ids_at_voxels = mask_3d[z_idx, y_idx, x_idx]
        else:
            z_idx = y_idx = x_idx = np.array([], dtype=int)
            track_ids_at_voxels = np.array([], dtype=int)

        x_pts = xh[x_idx] if len(x_idx) > 0 else np.array([])
        y_pts = yh[y_idx] if len(y_idx) > 0 else np.array([])
        z_pts = zh[z_idx] if len(z_idx) > 0 else np.array([])

        field_3d    = frame_cache[file_idx]['winterp']
        dbz_surface = frame_cache[file_idx]['dbz_surface']

        # ── Reflectivity contours on the floor ──
        if dbz_surface is not None:
            fx_in = (xh >= x_min - FLOOR_PADDING_KM) & (xh <= x_max + FLOOR_PADDING_KM)
            fy_in = (yh >= y_min - FLOOR_PADDING_KM) & (yh <= y_max + FLOOR_PADDING_KM)
            if np.any(fx_in) and np.any(fy_in):
                X_sub, Y_sub = np.meshgrid(xh[fx_in], yh[fy_in])
                dbz_sub = dbz_surface[np.ix_(fy_in, fx_in)]
                if np.any(np.isfinite(dbz_sub)):
                    ax.contour(X_sub, Y_sub, dbz_sub,
                               levels=np.arange(10, 70, 10), zdir='z', offset=float(zh[0]),
                               alpha=0.7, linewidths=1.2,
                               cmap=cmap_dbz, norm=Normalize(0, 70))

        if len(z_idx) > 0:
            # ── Column voxels colored by w ──
            color_vals = (field_3d[z_idx, y_idx, x_idx] if field_3d is not None
                          else np.ones(len(z_idx)))
            ax.scatter(x_pts, y_pts, z_pts, c=color_vals,
                       cmap=cmap_w, s=12, alpha=0.8,
                       vmin=W_VMIN, vmax=W_VMAX,
                       linewidth=0.3, edgecolors='k', zorder=10)

            # ── Column footprint shadowed on the floor ──
            xy_unique = np.unique(np.column_stack([x_pts, y_pts]), axis=0)
            ax.scatter(xy_unique[:, 0], xy_unique[:, 1],
                       np.full(len(xy_unique), float(zh[0])),
                       c='gray', s=12, alpha=0.25, edgecolors='none', zorder=5)

            # ── Track ID labels at each column's centroid ──
            for tid in np.unique(track_ids_at_voxels):
                tid_m = track_ids_at_voxels == tid
                ax.text(float(np.mean(x_pts[tid_m])),
                        float(np.mean(y_pts[tid_m])),
                        float(np.mean(z_pts[tid_m])),
                        f'T{tid}', fontsize=8, color='darkred', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
        else:
            ax.text((x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2,
                    'no columns', fontsize=9, ha='center', color='gray')

        # ── Axes ──
        ax.set_xlim(x_min - FLOOR_PADDING_KM, x_max + FLOOR_PADDING_KM)
        ax.set_ylim(y_min - FLOOR_PADDING_KM, y_max + FLOOR_PADDING_KM)
        ax.set_zlim(float(zh[0]), min(8.0, float(zh[-1])))
        ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
        ax.set_xlabel('X (km)', fontsize=15, labelpad=2)
        ax.set_ylabel('Y (km)', fontsize=15, labelpad=2)
        ax.set_zlabel('Z (km)', fontsize=15, labelpad=2)
        ax.tick_params(labelsize=15, pad=1)

        # ── Panel title: time relative to genesis and the tracks shown ──
        is_genesis = (file_idx == genesis_file_idx)
        rel_label = f't{"+ " if rel_time >= 0 else ""}{rel_time}'
        tid_str = ','.join(str(t) for t in selected_ids) if selected_ids else '—'
        title = f'{rel_label} T{tid_str}'
        if is_genesis:
            title += '  ★ GENESIS'
        ax.set_title(title, fontsize=15,
                     color='#E63946' if is_genesis else 'black',
                     fontweight='bold' if is_genesis else 'normal', pad=4)

    # ── One shared colorbar ──
    sm = mpl_cm.ScalarMappable(cmap=cmap_w, norm=norm_w)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])   # [left, bottom, width, height]
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical')
    cbar.set_label(W_LABEL, fontsize=15)
    cbar.ax.tick_params(labelsize=15)

    fig.suptitle(f'{run_id}  |  TLV {tlv_track_id}  |  {W_TITLE}',
                 fontsize=19, fontweight='bold', y=0.98)
    fig.subplots_adjust(left=0.01, right=0.91, top=0.95, bottom=0.01,
                        wspace=0.05, hspace=0.10)

    output_file = output_dir / f'{run_id}_TLV{tlv_track_id}_winterp.png'
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    gc.collect()
    print(f'    ✓ {output_file.name}')


# ════════════════════════════════════════════════════════════════════════
# Per-member processing
# ════════════════════════════════════════════════════════════════════════

def process_member(run_info, output_dir):
    """Make one figure for every qualifying TLV in one ensemble member.
    Returns the number of figures made."""
    run_id, cm1_dir = run_info['run_id'], run_info['cm1_dir']
    print(f'\n{"=" * 70}\nProcessing: {run_id} (scheme: {run_info["scheme"]})\n{"=" * 70}')

    try:
        tlv_df = pd.read_csv(run_info['tlv_path'])
        zdr_df = pd.read_csv(run_info['zdr_path'])
    except Exception as e:
        print(f'  ⚠ Error loading CSVs: {e}')
        return 0
    print(f'  Loaded: {len(tlv_df)} TLV detections, {len(zdr_df)} ZDR detections')

    overlap = set(tlv_df['file_number'].unique()) & set(zdr_df['file_index'].unique())
    if len(overlap) == 0:
        print('  ⚠ No time overlap between TLV and ZDR detections — skipping')
        return 0
    print(f'  ✓ Time alignment: {len(overlap)} overlapping timepoints')

    zdr_df = filter_zdr_by_persistence(zdr_df, MIN_CONSECUTIVE_FRAMES)
    valid_track_ids = list(zdr_df['track_id'].unique())
    if len(valid_track_ids) == 0:
        print('  ⚠ No persistent ZDR tracks — skipping')
        return 0

    mask_ds = xr.open_dataset(run_info['mask_path'])
    try:
        mask_times = set(int(v) for v in mask_ds['time'].values)
        ref_zh, ref_yh, ref_xh = mask_ds['zh'].values, mask_ds['yh'].values, mask_ds['xh'].values
        print(f'  Mask grid: {len(ref_xh)}×{len(ref_yh)}×{len(ref_zh)} (nx×ny×nz)')

        # Every file's grid is checked; details print once per member
        grid = {'cm1_reported': False, 'crsim_reported': False}

        plots_created = 0
        for tlv_track_id, tlv_track in tlv_df.groupby('track_id'):
            tlv_track = tlv_track.sort_values('file_number')
            genesis_time = int(tlv_track['file_number'].iloc[0])   # first detection

            # ── TLV must persist ──
            longest = longest_consecutive_run(tlv_track['file_number'].unique())
            if longest < MIN_TLV_DURATION:
                print(f'  ⊘ TLV {tlv_track_id}: longest consecutive run = {longest} min '
                      f'(need ≥{MIN_TLV_DURATION})')
                continue
            print(f'\n  → TLV {tlv_track_id}: genesis={genesis_time}, '
                  f'longest consecutive={longest} min')

            # ── Genesis window, limited to frames present in the mask file ──
            full_window = list(range(genesis_time - PRE_GENESIS_WINDOW,
                                     genesis_time + POST_GENESIS_WINDOW + 1))
            window_indices = [idx for idx in full_window if idx in mask_times]
            if len(window_indices) == 0:
                print('    ⚠ No mask data in window — skipping')
                continue
            if len(window_indices) < len(full_window):
                print(f'    Window truncated: {len(window_indices)}/{len(full_window)} frames '
                      f'(idx {window_indices[0]}–{window_indices[-1]})')
            else:
                print(f'    Window: idx {window_indices[0]}–{window_indices[-1]} '
                      f'({len(window_indices)} frames)')
            window_zdr = zdr_df[zdr_df['file_index'].isin(window_indices)]

            # ── Optional exclusions for this TLV ──
            excluded = EXCLUDE_ZDR_TRACKS.get((run_id, int(tlv_track_id)), set())
            if excluded:
                present = set(int(t) for t in window_zdr['track_id'].unique())
                window_zdr = window_zdr[~window_zdr['track_id'].isin(excluded)].copy()
                print(f'    ZDR tracks excluded for this TLV: {sorted(excluded)}')
                not_found = excluded - present
                if not_found:
                    print(f'    ⚠ excluded track(s) {sorted(not_found)} are not in this '
                          f'window — no effect. Present: {sorted(present)}')

            # ── Eligibility gate ──
            if not has_eligible_track(window_zdr, ELIGIBILITY_MIN_CONSECUTIVE_FRAMES):
                print(f'    ⚠ No ZDR track has ≥{ELIGIBILITY_MIN_CONSECUTIVE_FRAMES} '
                      f'consecutive frames in the window — skipping')
                continue

            # ── Every remaining track present at each frame ──
            track_selection = {
                idx: window_zdr[window_zdr['file_index'] == idx]['track_id'].unique().tolist()
                for idx in window_indices}

            axis_limits = compute_window_axis_limits(
                mask_ds, window_indices, valid_track_ids, AXIS_PADDING_KM)
            print(f'    Axis limits: x=[{axis_limits[0]:.1f}, {axis_limits[1]:.1f}] '
                  f'y=[{axis_limits[2]:.1f}, {axis_limits[3]:.1f}] '
                  f'z=[{axis_limits[4]:.1f}, {axis_limits[5]:.1f}]')

            print(f'    Loading {len(window_indices)} frames...')
            frame_cache = preload_window_fields(
                window_indices, cm1_dir, ref_zh, ref_yh, ref_xh, grid)

            plot_genesis_3d_panels(
                mask_ds, window_indices, genesis_time, track_selection, frame_cache,
                run_id, tlv_track_id, axis_limits, output_dir)
            plots_created += 1

            del frame_cache   # each window can hold several GB
            gc.collect()
    finally:
        mask_ds.close()

    print(f'\n  Summary: {plots_created} figure(s) created for {run_id}')
    return plots_created


# ════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f'\n{"=" * 70}\nZDR COLUMN 3D VISUALIZATION AROUND TLV GENESIS (w)\n{"=" * 70}')
    print(f'Base directory:  {BASE_DIR}')
    print(f'Output:          {output_dir}')
    print(f'Window:          -{PRE_GENESIS_WINDOW} to +{POST_GENESIS_WINDOW} min')
    print(f'ZDR exclusions:  {len(EXCLUDE_ZDR_TRACKS)} TLV(s) with exclusions')
    if MEMBER_FILTER:
        print(f'Member filter:   {MEMBER_FILTER}')
    print(f'{"=" * 70}\n')

    print('Discovering ensemble members...')
    runs = discover_runs(BASE_DIR, member_filter=MEMBER_FILTER)
    print(f'Found {len(runs)} eligible members\n')

    if MEMBER_FILTER:
        requested = {MEMBER_FILTER} if isinstance(MEMBER_FILTER, str) else set(MEMBER_FILTER)
        not_found = requested - {r['run_id'] for r in runs}
        if not_found:
            print(f'⚠ Requested but not found: {sorted(not_found)}\n')

    if len(runs) == 0:
        print('⚠ No runs found. Check BASE_DIR and the folder names in discover_runs().')
        return

    total_plots = 0
    for run_info in runs:
        try:
            total_plots += process_member(run_info, output_dir)
        except KeyboardInterrupt:
            print('\nInterrupted by user')
            break
        except Exception as e:
            print(f'  ✗ ERROR processing {run_info["run_id"]}: {e}')
            import traceback
            traceback.print_exc()

    print(f'\n{"=" * 70}\n✓ Complete! {total_plots} figure(s) created in {output_dir}/\n{"=" * 70}')


if __name__ == '__main__':
    main()

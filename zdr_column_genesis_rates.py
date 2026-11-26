#!/usr/bin/env python3
"""
Genesis-relative rate of change of ZDR-column geometry: NSSL 2M vs 3M.

For each qualifying tornado-like vortex (TLV), measures ZDR columns in a
window around genesis and plots the ensemble-mean rate of change of three
geometric quantities, 2M vs 3M.

Figures (in OUTPUT_DIR/genesis/):
    genesis_total_volume_km3_absolute_rate.png
    genesis_footprint_km2_absolute_rate.png
    genesis_p95_top_km_absolute_rate.png

Method
------
1. Keep ZDR tracks persisting >= MIN_CONSECUTIVE_FRAMES consecutive frames.
2. A TLV qualifies if its longest consecutive run >= MIN_TLV_DURATION
   frames. Genesis = first detection.
3. Each frame from genesis - PRE_GENESIS_WINDOW to genesis +
   POST_GENESIS_WINDOW (+ GRADIENT_PAD each side) is measured over the
   union of all persistent ZDR column voxels:
     total_volume_km3 : summed voxel volume
     footprint_km2    : area of unique (y, x) grid columns containing a voxel
     p95_top_km       : 95th pct, across those (y, x), of the top face of
                        each location's highest voxel
   These depend only on which voxels are column voxels, not how the tracker
   splits them into objects, so track merges/splits don't change them.
   Frames with no column voxels are treated as missing.
4. Per-TLV rate = central difference (np.gradient) of its own series.
   GRADIENT_PAD makes every plotted point a central difference. A rate is
   missing if its value or either neighbor is missing.
5. Ensemble rate = mean of per-TLV rates at each relative time (ignoring
   missing values), separately for 2M and 3M.

Inputs (per member, under BASE_DIR)
------
run_id = '{scheme}_{event}_{member}', e.g. '2m_torV2_n03'.
zdr_simplified_analysisVOXELF_{run_id}/
    detections_{run_id}.csv    track_id, file_index
    column_masks_{run_id}.nc   track_id(time, zh, yh, xh); 0 = no column;
                               time = CM1 file index; zh, yh, xh in km
tlv_analysis_094_{run_id}/tlv_detections.csv    track_id, file_number
coffer_cm1_nssl{scheme}_{event}_{member}/
    Must exist for the member to be included (see discover_runs).
"""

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


# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR = '/scratch/negishi/msiers'
OUTPUT_DIR = 'zdr_genesis_publicF'

# ── TLV exclusions ────────────────────────────────────────────────────
# Format: '{run_id}_tlv{tlv_track_id}'
EXCLUDE_TLVS = { '2m_torV2_n03','2m_torV2_n08_tlv1', '2m_torV2_n09_tlv2', '2m_torV2_n10_tlv2',
                '2m_torV2_n13_tlv1', '3m_torV2_n01_tlv2', '3m_torV2_n09_tlv1'}

# ── ZDR column track exclusions, scoped to one TLV's genesis window ───
# Format: {(run_id, tlv_track_id): {zdr_track_id, ...}}
# Removes them from that TLV's window only; other TLVs in the member keep them.
EXCLUDE_ZDR_TRACKS = {('2m_torV2_n07', 1): {10}, ('2m_torV2_n11', 1): {7},
                      ('3m_torV2_n02', 1): {10}, ('3m_torV2_n04', 1): {13}}

# ── ZDR column track exclusions at specific genesis-relative times ────
# Format: {(run_id, tlv_track_id): {zdr_track_id: {rel_time, ...}}}
# Removes the track only at the listed relative times within that TLV's window.
EXCLUDE_ZDR_TRACKS_AT_RELTIMES = {('3m_torV2_n06', 2): {9: {-6, -5, -4, -3}}}

# ── Filtering and window ──────────────────────────────────────────────
MIN_CONSECUTIVE_FRAMES = 3   # ZDR track persistence
MIN_TLV_DURATION = 5         # TLV longest consecutive run
PRE_GENESIS_WINDOW = 5
POST_GENESIS_WINDOW = 5
GRADIENT_PAD = 1             # extra frames each side, not plotted

# ── Fields and display ────────────────────────────────────────────────
FIELDS = ['total_volume_km3', 'footprint_km2', 'p95_top_km']
FIELD_DISPLAY = {
    'total_volume_km3': {'unit': 'km³',
                         'title': 'Total Column Volume [voxel-set]'},
    'footprint_km2':    {'unit': 'km²',
                         'title': 'Column Footprint / Shadow [voxel-set]'},
    'p95_top_km':       {'unit': 'km',
                         'title': 'Column Top, 95th pct of locations [voxel-set]'},
}
COLORS = {'2m': '#2E86AB', '3m': '#E63946'}


# ── Data discovery and filtering ──────────────────────────────────────

def discover_runs(base_dir):
    """Find every member that has ZDR detections, a column mask, TLV
    detections and a CM1 directory. Returned sorted by (scheme, event, member).
    """
    base_path = Path(base_dir)
    runs = []
    zdr_pattern = re.compile(r'zdr_simplified_analysisENVTEMPF_(\d+m)_(\w+)_(n\d+)')
    for zdr_folder in base_path.glob('zdr_simplified_analysisENVTEMPF_*'):
        if not zdr_folder.is_dir():
            continue
        match = zdr_pattern.search(zdr_folder.name)
        if not match:
            continue
        scheme, event, member = match.groups()
        run_id = f'{scheme}_{event}_{member}'
        tlv_folder = base_path / f'tlv_analysis_094_{run_id}'
        cm1_dir = base_path / f'coffer_cm1_nssl{scheme}_{event}_{member}'
        tlv_csv = tlv_folder / 'tlv_detections.csv'
        zdr_csv = zdr_folder / f'detections_{run_id}.csv'
        mask_nc = zdr_folder / f'column_masks_{run_id}.nc'
        missing = []
        if not tlv_csv.exists():  missing.append('TLV CSV')
        if not zdr_csv.exists():  missing.append('ZDR CSV')
        if not mask_nc.exists():  missing.append('column mask NC')
        if not cm1_dir.exists():  missing.append('CM1 directory')
        if missing:
            print(f'  Skipping {run_id}: missing {", ".join(missing)}')
            continue
        runs.append({'scheme': scheme, 'event': event, 'member': member,
                     'run_id': run_id, 'tlv_path': tlv_csv,
                     'zdr_path': zdr_csv, 'mask_path': mask_nc})
    runs.sort(key=lambda x: (x['scheme'], x['event'], x['member']))
    return runs


def longest_consecutive_run(frames):
    """Length of the longest run of consecutive integers in an already-sorted
    sequence. A repeated value breaks the run."""
    if len(frames) == 0:
        return 0
    max_run = current_run = 1
    for i in range(1, len(frames)):
        if frames[i] == frames[i - 1] + 1:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run


def persistent_track_ids(zdr_df, min_consecutive):
    """IDs of ZDR tracks detected in at least min_consecutive consecutive frames."""
    return {track_id for track_id, group in zdr_df.groupby('track_id')
            if longest_consecutive_run(sorted(group['file_index'].values))
            >= min_consecutive}


# ── Geometry ──────────────────────────────────────────────────────────

def cell_thickness_km(zh):
    """Vertical cell thickness from cell-center heights: centered difference
    in the interior, one-sided at the bottom and top levels."""
    dz = np.zeros(len(zh))
    for i in range(len(zh)):
        if i == 0:
            dz[i] = zh[1] - zh[0]
        elif i == len(zh) - 1:
            dz[i] = zh[-1] - zh[-2]
        else:
            dz[i] = (zh[i + 1] - zh[i - 1]) / 2.0
    return dz


def column_geometry(mask_3d, track_ids, zh, dz_km, dx_km, dy_km, voxel_volumes_km3):
    """Volume, footprint and p95 top of the voxels belonging to track_ids.
    Returns None if no voxel belongs to any of track_ids."""
    selected = np.isin(mask_3d, list(track_ids)) & (mask_3d > 0)
    if not np.any(selected):
        return None

    z_idx, y_idx, x_idx = np.where(selected)
    total_volume = float(np.sum(voxel_volumes_km3[z_idx]))

    yx, inv = np.unique(np.column_stack([y_idx, x_idx]), axis=0,
                        return_inverse=True)
    inv = np.asarray(inv).ravel()   # NumPy 2.0.0 returned a 2-D inverse
    footprint = float(len(yx)) * dx_km * dy_km

    # Highest voxel at each (y, x), then the top face of that cell
    top_z = np.zeros(len(yx), dtype=np.int64)
    np.maximum.at(top_z, inv, z_idx.astype(np.int64))
    top_km = zh[top_z] + dz_km[top_z] / 2.0
    p95_top = float(np.percentile(top_km, 95))

    return {'total_volume_km3': total_volume,
            'footprint_km2': footprint,
            'p95_top_km': p95_top}


# ── Genesis-window collection ─────────────────────────────────────────

def collect_genesis_geometry(runs):
    """Measure column geometry in each qualifying TLV's genesis window.

    Returns per_tlv_data:
        {tlv_key: {'scheme': '2m'|'3m', rel_time: {field: value}, ...}}
    """
    per_tlv_data = {}
    fired_tlv_excl = set()
    fired_zdr_excl = set()

    for run_info in runs:
        run_id = run_info['run_id']
        scheme = run_info['scheme']
        print(f'\n{run_id}')

        try:
            tlv_df = pd.read_csv(run_info['tlv_path'])
            zdr_df = pd.read_csv(run_info['zdr_path'])
        except Exception as e:
            print(f'  Warning: error loading CSVs: {e}')
            continue
        if len(tlv_df) == 0:
            print('  No TLVs, skipping')
            continue

        valid_track_ids = persistent_track_ids(zdr_df, MIN_CONSECUTIVE_FRAMES)
        if len(valid_track_ids) == 0:
            print('  No persistent ZDR tracks, skipping')
            continue

        mask_ds = xr.open_dataset(run_info['mask_path'])
        idx_to_frame = {int(v): i for i, v in enumerate(mask_ds['time'].values)}
        zh = mask_ds['zh'].values
        yh = mask_ds['yh'].values
        xh = mask_ds['xh'].values
        if not (np.nanmax(zh) < 100 and np.nanmax(xh) < 1000 and np.nanmax(yh) < 1000):
            raise RuntimeError(f'{run_id}: mask coordinates do not look like km.')

        dz_km = cell_thickness_km(zh)
        dx_km = float(xh[1] - xh[0])
        dy_km = float(yh[1] - yh[0])
        voxel_volumes_km3 = dx_km * dy_km * dz_km

        for tlv_track_id, tlv_track in tlv_df.groupby('track_id'):
            tlv_track = tlv_track.sort_values('file_number')
            genesis_time = int(tlv_track['file_number'].iloc[0])

            longest = longest_consecutive_run(sorted(tlv_track['file_number'].unique()))
            if longest < MIN_TLV_DURATION:
                print(f'  TLV {tlv_track_id}: longest consecutive run = {longest} '
                      f'(need >= {MIN_TLV_DURATION})')
                continue

            tlv_key = f'{run_id}_tlv{tlv_track_id}'
            if tlv_key in EXCLUDE_TLVS:
                fired_tlv_excl.add(tlv_key)
                print(f'  TLV {tlv_track_id}: excluded (EXCLUDE_TLVS)')
                continue
            print(f'  TLV {tlv_track_id}: genesis = {genesis_time}, '
                  f'longest consecutive run = {longest}')

            # ZDR track exclusions for this TLV only
            excl_key = (run_id, int(tlv_track_id))
            excl = EXCLUDE_ZDR_TRACKS.get(excl_key, set())
            if excl:
                missing = excl - valid_track_ids
                if missing:
                    raise RuntimeError(
                        f'EXCLUDE_ZDR_TRACKS[{excl_key}] lists track(s) {sorted(missing)} '
                        f'not in the persistent set {sorted(valid_track_ids)}.')
                fired_zdr_excl.add(excl_key)
                print(f'    Excluding ZDR tracks {sorted(excl)} for this TLV')
            window_track_ids = valid_track_ids - excl
            if len(window_track_ids) == 0:
                print('    No ZDR tracks remain after exclusion, skipping')
                continue

            windowed = EXCLUDE_ZDR_TRACKS_AT_RELTIMES.get(excl_key, {})
            missing_w = set(windowed) - window_track_ids
            if missing_w:
                raise RuntimeError(
                    f'EXCLUDE_ZDR_TRACKS_AT_RELTIMES[{excl_key}] lists track(s) '
                    f'{sorted(missing_w)} not available for this TLV '
                    f'{sorted(window_track_ids)}.')

            window = range(genesis_time - PRE_GENESIS_WINDOW - GRADIENT_PAD,
                           genesis_time + POST_GENESIS_WINDOW + GRADIENT_PAD + 1)
            window_indices = [idx for idx in window if idx in idx_to_frame]
            if len(window_indices) == 0:
                print('    No mask frames in window, skipping')
                continue

            per_tlv_data[tlv_key] = {'scheme': scheme}

            for file_idx in window_indices:
                rel_time = file_idx - genesis_time

                frame_track_ids = window_track_ids
                drop = {tid for tid, rts in windowed.items() if rel_time in rts}
                if drop:
                    frame_track_ids = window_track_ids - drop
                    fired_zdr_excl.add(excl_key)

                mask_3d = mask_ds['track_id'].isel(time=idx_to_frame[file_idx]).values
                geom = column_geometry(mask_3d, frame_track_ids, zh, dz_km,
                                       dx_km, dy_km, voxel_volumes_km3)
                if geom is None:
                    continue   # no column voxels: frame treated as missing
                per_tlv_data[tlv_key][rel_time] = geom

        mask_ds.close()
        gc.collect()

    # Report any declared exclusion that never took effect
    unfired = ([f'EXCLUDE_TLVS: {k}' for k in sorted(EXCLUDE_TLVS - fired_tlv_excl)] +
               [f'EXCLUDE_ZDR_TRACKS / _AT_RELTIMES: {k}' for k in sorted(
                   (set(EXCLUDE_ZDR_TRACKS) | set(EXCLUDE_ZDR_TRACKS_AT_RELTIMES))
                   - fired_zdr_excl)])
    if unfired:
        print('\nWARNING: declared exclusion(s) that never took effect '
              '(member not found, TLV failed MIN_TLV_DURATION, or wrong id):')
        for line in unfired:
            print(f'  {line}')

    return per_tlv_data


# ── Rates ─────────────────────────────────────────────────────────────

def per_tlv_rates(tlv_rec, field, relative_times):
    """Central-difference rate of one TLV's series, on the padded window,
    sliced back to relative_times. NaN wherever the TLV's own value is NaN."""
    extended_times = range(relative_times[0] - GRADIENT_PAD,
                           relative_times[-1] + GRADIENT_PAD + 1)
    vals_ext = np.array([tlv_rec.get(rt, {}).get(field, np.nan)
                         for rt in extended_times], dtype=float)
    rates_ext = np.gradient(vals_ext)
    if GRADIENT_PAD > 0:
        rates = rates_ext[GRADIENT_PAD:len(rates_ext) - GRADIENT_PAD]
        vals = vals_ext[GRADIENT_PAD:len(vals_ext) - GRADIENT_PAD]
    else:
        rates, vals = rates_ext, vals_ext
    rates = rates.copy()
    rates[np.isnan(vals)] = np.nan
    return rates


def ensemble_rates(per_tlv_data, scheme, relative_times):
    """Mean of per-TLV rates at each relative time, for one scheme."""
    stacks = {f: [] for f in FIELDS}
    for tlv_rec in per_tlv_data.values():
        if tlv_rec['scheme'] != scheme:
            continue
        for field in FIELDS:
            stacks[field].append(per_tlv_rates(tlv_rec, field, relative_times))

    out = {}
    for field in FIELDS:
        if stacks[field]:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                out[field] = np.nanmean(np.array(stacks[field]), axis=0).tolist()
        else:
            out[field] = [np.nan] * len(relative_times)
    return out


# ── Plotting ──────────────────────────────────────────────────────────

def plot_genesis_rates(rates, relative_times, output_subdir):
    """One figure per field: 2M vs 3M ensemble rate around genesis."""
    x_pos = list(relative_times)
    for field in FIELDS:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        fd = FIELD_DISPLAY[field]

        ax.plot(x_pos, rates['2m'][field], 'o-', color=COLORS['2m'],
                label='2m Ensemble', linewidth=2.5, markersize=7, zorder=3)
        ax.plot(x_pos, rates['3m'][field], 's-', color=COLORS['3m'],
                label='3m Ensemble', linewidth=2.5, markersize=7, zorder=3)
        ax.fill_between(x_pos, 0, rates['2m'][field], color=COLORS['2m'],
                        alpha=0.15, zorder=1)
        ax.fill_between(x_pos, 0, rates['3m'][field], color=COLORS['3m'],
                        alpha=0.15, zorder=1)

        ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.3)
        ax.axvline(0, color='black', linestyle=':', linewidth=2.5,
                   label='Genesis', alpha=0.6, zorder=10)

        ax.set_ylabel(f'Rate ({fd["unit"]}/min)', fontweight='bold', fontsize=13)
        ax.set_xlabel('Time Relative to Genesis (min)', fontweight='bold', fontsize=13)
        ax.set_title(f'{fd["title"]} [Ensemble] — Rate (2m vs 3m)',
                     fontsize=12, fontweight='bold', pad=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=10, framealpha=0.95)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_pos, fontsize=10)

        plt.tight_layout()
        fname = f'genesis_{field}_absolute_rate.png'
        plt.savefig(output_subdir / fname, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'  Saved: {fname}')


# ── Main ──────────────────────────────────────────────────────────────

def run_analysis(base_dir=BASE_DIR):
    """Discover members, collect genesis-window geometry, compute ensemble
    rates. Returns (per_tlv_data, rates, relative_times); rates is None if no
    TLV has data at genesis."""
    relative_times = list(range(-PRE_GENESIS_WINDOW, POST_GENESIS_WINDOW + 1))

    runs = discover_runs(base_dir)
    print(f'Found {len(runs)} ensemble members')
    if len(runs) == 0:
        return {}, None, relative_times

    per_tlv_data = collect_genesis_geometry(runs)

    has_genesis = any(np.isfinite(rec.get(0, {}).get(FIELDS[0], np.nan))
                      for rec in per_tlv_data.values())
    if not has_genesis:
        return per_tlv_data, None, relative_times

    rates = {s: ensemble_rates(per_tlv_data, s, relative_times) for s in ('2m', '3m')}
    return per_tlv_data, rates, relative_times


def main():
    per_tlv_data, rates, relative_times = run_analysis(BASE_DIR)
    if rates is None:
        print('No genesis-window data collected; no figures written.')
        return
    genesis_dir = Path(OUTPUT_DIR) / 'genesis'
    genesis_dir.mkdir(exist_ok=True, parents=True)
    plot_genesis_rates(rates, relative_times, genesis_dir)
    n = {s: sum(r['scheme'] == s for r in per_tlv_data.values()) for s in ('2m', '3m')}
    print(f'Done: {n["2m"]} 2m TLVs, {n["3m"]} 3m TLVs. Figures in {genesis_dir}')


if __name__ == '__main__':
    main()

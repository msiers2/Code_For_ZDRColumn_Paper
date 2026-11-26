#!/usr/bin/env python
# coding: utf-8
# =============================================================================
# Full-Duration Per-Member Violins: 2M vs 3M
# =============================================================================
# One dot per ensemble member: members are independent realizations, unlike
# voxels or frames, which are autocorrelated. Descriptive only, no statistics.
#
# Inputs, per member:
#   column_masks_*.nc   ZDR column geometry, every frame (from the ZDR script)
#   detections_*.csv    ZDR track persistence filter
#   tlv_detections.csv  TLV metrics
#   cm1out_*.nc         'winterp' at column voxels (only if COMPUTE_W)
#
# Outputs, in OUTPUT_DIR:
#   frame_metrics.csv, member_summary.csv
#   violin_*.png            pooled: one violin per scheme
#   by_event/violin_*.png   split: [torV2 2M | 3M]  [ntV2 2M | 3M]
# ntV2 members have no TLVs, so TLV panels appear in pooled form only.
#
# Logic shared with zdr_micro_comparison.py (keep in sync):
#   filter_zdr_by_persistence, voxel_set_metrics_from_mask,
#   get_longest_consecutive_run, build_grid_arrays, MIN_CONSECUTIVE_FRAMES,
#   MIN_TLV_DURATION, EXCLUDE_TLVS, COLORS.
# =============================================================================

import gc
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=RuntimeWarning)

# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = '/scratch/negishi/msiers'
OUTPUT_DIR = 'zdr_tlv_member_violins2'

# Directory names from the current detection scripts. Keep 'ENVTEMPF_' exact:
# a looser 'ENVTEMP*' also matches the older ENVTEMP_ runs and mixes generations.
ZDR_DIR_GLOB = 'zdr_simplified_analysisENVTEMPF_*'
ZDR_DIR_REGEX = re.compile(r'zdr_simplified_analysisENVTEMPF_(\d+m)_(\w+)_(n\d+)')
TLV_DIR_TEMPLATE = 'tlv_analysis_094_{scheme}_{event}_{member}'

MEMBER_FILTER = None          # None = all members; or a single run_id

# ── In-column vertical velocity (CM1 'winterp') ───────────────────────
COMPUTE_W = True              # False = geometry only, no CM1 reads (much faster)
CM1_BASE_DIR = BASE_DIR
CM1_DIR_TEMPLATE = 'coffer_cm1_nssl{scheme}_{event}_{member}'

# ── Filtering (same as the genesis script) ────────────────────────────
MIN_CONSECUTIVE_FRAMES = 3    # ZDR track persistence
MIN_TLV_DURATION = 5          # minutes, on the longest consecutive run

EXCLUDE_TLVS = {'2m_torV2_n08_tlv1', '2m_torV2_n09_tlv2', '2m_torV2_n10_tlv2',
                '2m_torV2_n13_tlv1', '3m_torV2_n01_tlv2', '3m_torV2_n09_tlv1'}

# EXCLUDE_ZDR_TRACKS is not applied. Its entries are scoped to one TLV's genesis
# window; flattened member-wide over the full run, they would re-create the union
# the genesis script removed. Announced at runtime.

# ── Plot styling (matches the genesis script) ─────────────────────────
COLORS = {'2m': '#2E86AB', '3m': '#E63946'}
DPI = 300

# By-event figures: these events first, in order; any others follow by raw name.
EVENT_ORDER = ['torV2', 'ntV2']
EVENT_LABELS = {'torV2': 'Tornadic', 'ntV2': 'Non-tornadic'}
BY_EVENT_SUBDIR = 'by_event'

# (field, per-member statistic, title, unit). Statistics:
#   mean_all     : empty frames count as 0, divided by all frames. For EXTENSIVE
#                  fields (an empty frame holds 0 km3); folds in intermittency.
#   mean_present : mean over frames with columns. For INTENSIVE fields, where 0
#                  would conflate "columns are shallower" with "columns are rarer".
#   max          : max over frames with columns.
GEOMETRY_PLOTS = [
    ('total_volume_km3', 'mean_all',     'Mean Column Volume',    'km³'),
    ('total_volume_km3', 'max',          'Peak Column Volume',    'km³'),
    ('footprint_km2',    'mean_all',     'Mean Column Footprint', 'km²'),
    ('footprint_km2',    'max',          'Peak Column Footprint', 'km²'),
    ('p95_top_km',       'mean_present', 'Mean Column Top (p95)', 'km'),
    ('p95_top_km',       'max',          'Peak Column Top (p95)', 'km'),
]

# In-column w is intensive, so mean_present. w_max is the per-frame max,
# averaged over frames: the typical peak updraft in the columns.
W_PLOTS = [
    ('w_mean_ms', 'mean_present', 'Mean In-Column w', 'm/s'),
    ('w_max_ms',  'mean_present', 'Mean Peak In-Column w', 'm/s'),
    ('w_p90_ms',  'mean_present', 'Mean In-Column w (90th percentile)', 'm/s'),
]
W_FIELDS = ['w_mean_ms', 'w_max_ms', 'w_p90_ms']

TLV_PLOTS = [
    ('tlv_mean_sfc_wspd_ms',  'Mean Surface Wind Speed',      'm/s'),
    ('tlv_max_sfc_wspd_ms',   'Peak Surface Wind Speed',      'm/s'),
    ('tlv_mean_abs_vorticity', 'Mean |Vertical Vorticity|',   's⁻¹'),
    ('tlv_max_abs_vorticity',  'Peak |Vertical Vorticity|',   's⁻¹'),
    ('tlv_mean_duration_min',  'Mean TLV Duration',           'min'),
]

VOXEL_SET_FIELDS = ['total_volume_km3', 'footprint_km2', 'p95_top_km', 'n_tracks']


# =============================================================================
# SHARED WITH zdr_micro_comparison.py
# =============================================================================

def filter_zdr_by_persistence(zdr_df, min_consecutive=3):
    """Keep only ZDR tracks with at least min_consecutive consecutive frames."""
    valid_tracks = []
    for track_id, group in zdr_df.groupby('track_id'):
        frames = sorted(group['file_index'].values)
        if len(frames) < min_consecutive:
            continue
        max_consec, cur = 1, 1
        for i in range(1, len(frames)):
            if frames[i] == frames[i-1] + 1:
                cur += 1; max_consec = max(max_consec, cur)
            else:
                cur = 1
        if max_consec >= min_consecutive:
            valid_tracks.append(track_id)
    filtered = zdr_df[zdr_df['track_id'].isin(valid_tracks)].copy()
    return filtered


def get_longest_consecutive_run(tlv_track):
    """Longest run of consecutive file_number values, e.g. [10,11,12,18,19] -> 3."""
    frames = sorted(tlv_track['file_number'].unique())

    if len(frames) == 0:
        return 0

    max_run = 1
    current_run = 1

    for i in range(1, len(frames)):
        if frames[i] == frames[i-1] + 1:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1

    return max_run


def voxel_set_metrics_from_mask(mask_3d, valid_track_ids, zh, dz_spacing_km,
                                dx_km, dy_km, voxel_volumes_km3,
                                track_subset=None):
    """
    Geometry of the lit voxel set, independent of how the tracker split it into
    tracks, so track birth, death and merger cannot change it.

      total_volume_km3 : sum of each voxel's own cell volume
      footprint_km2    : unique (y,x) columns occupied, times dx*dy. No height band,
                         so no free parameter; a tilted column casts a larger one.
      p95_top_km       : per (y,x), the top face of its highest voxel (zh + dz/2),
                         then the 95th percentile across locations. Weighted by
                         location, so thick upper cells don't skew it; p95, so one
                         stray voxel can't set the top.
      n_tracks         : distinct tracks. Depends on the partition, so it is a CSV
                         diagnostic only, never plotted.

    All-NaN for a frame with no lit voxels; callers decide if that means 0 or undefined.
    """
    selected = np.isin(mask_3d, list(valid_track_ids)) & (mask_3d > 0)
    if track_subset is not None:
        selected &= np.isin(mask_3d, list(track_subset))

    nan_result = {f: np.nan for f in VOXEL_SET_FIELDS}
    if not np.any(selected):
        return nan_result

    z_idx, y_idx, x_idx = np.where(selected)
    tids = mask_3d[z_idx, y_idx, x_idx]

    total_volume = float(np.sum(voxel_volumes_km3[z_idx]))

    yx, inv = np.unique(np.column_stack([y_idx, x_idx]), axis=0,
                        return_inverse=True)
    # NumPy 2.0.0 returned a 2-D inverse here (reverted in 2.0.1); flatten so
    # maximum.at works on any version.
    inv = np.asarray(inv).ravel()
    footprint = float(len(yx)) * dx_km * dy_km

    # Highest z index per (y,x). Zero init is safe because z indices are >= 0.
    top_z = np.zeros(len(yx), dtype=np.int64)
    np.maximum.at(top_z, inv, z_idx.astype(np.int64))
    top_km = zh[top_z] + dz_spacing_km[top_z] / 2.0
    p95_top = float(np.percentile(top_km, 95))

    return {
        'total_volume_km3': total_volume,
        'footprint_km2': footprint,
        'p95_top_km': p95_top,
        'n_tracks': float(len(np.unique(tids))),
    }


def build_grid_arrays(ref_zh, ref_xh, ref_yh):
    """Cell thickness and per-cell volume, midpoint convention (end cells take the
    one available spacing). Matches cell_dz_km in both detection scripts, so
    volumes are comparable to theirs."""
    dz_spacing_km = np.zeros(len(ref_zh))
    for i in range(len(ref_zh)):
        if i == 0:
            dz_spacing_km[i] = ref_zh[1] - ref_zh[0]
        elif i == len(ref_zh) - 1:
            dz_spacing_km[i] = ref_zh[-1] - ref_zh[-2]
        else:
            dz_spacing_km[i] = (ref_zh[i+1] - ref_zh[i-1]) / 2.0

    dx_km = float(ref_xh[1] - ref_xh[0])
    dy_km = float(ref_yh[1] - ref_yh[0])
    voxel_volumes_km3 = dx_km * dy_km * dz_spacing_km
    return dz_spacing_km, dx_km, dy_km, voxel_volumes_km3


def discover_runs(base_dir, member_filter=None):
    """Members with a ZDR mask, ZDR CSV and TLV CSV; a member missing any of the
    three is skipped entirely. A missing CM1 directory does not skip a member:
    only its in-column w is missing (and reported)."""
    base_path = Path(base_dir)
    runs = []
    for zdr_folder in base_path.glob(ZDR_DIR_GLOB):
        if not zdr_folder.is_dir():
            continue
        match = ZDR_DIR_REGEX.search(zdr_folder.name)
        if not match:
            continue
        scheme, event, member = match.groups()
        run_id = f'{scheme}_{event}_{member}'
        if member_filter and run_id != member_filter:
            continue
        tlv_folder = base_path / TLV_DIR_TEMPLATE.format(
            scheme=scheme, event=event, member=member)
        tlv_csv = tlv_folder / 'tlv_detections.csv'
        zdr_csv = zdr_folder / f'detections_{run_id}.csv'
        mask_nc = zdr_folder / f'column_masks_{run_id}.nc'
        missing = []
        if not tlv_csv.exists():
            missing.append('TLV CSV')
        if not zdr_csv.exists():
            missing.append('ZDR CSV')
        if not mask_nc.exists():
            missing.append('column mask NC')
        if missing:
            print(f'  Skipping {run_id}: missing {", ".join(missing)}')
            continue
        runs.append({
            'scheme': scheme, 'event': event, 'member': member,
            'run_id': run_id,
            'tlv_path': tlv_csv, 'zdr_path': zdr_csv, 'mask_path': mask_nc,
            'cm1_dir': Path(CM1_BASE_DIR) / CM1_DIR_TEMPLATE.format(
                scheme=scheme, event=event, member=member),
        })
    runs.sort(key=lambda x: (x['scheme'], x['event'], x['member']))
    return runs


# =============================================================================
# IN-COLUMN VERTICAL VELOCITY
# =============================================================================

def column_w_metrics(selected, cm1_dir, file_idx):
    """Mean, max and p90 of CM1 'winterp' over the selected column voxels.

    Grid-point statistics (each voxel counts once), the same kind of statistic as
    the detection's p75(w) >= 4.5 m/s gate. That gate was applied per fragment
    before merging, so this describes detected columns, not all high-ZDR regions.
    The mask is on the CM1 grid, so it indexes winterp directly. NaNs if the CM1
    file is missing or has no finite w at these voxels.
    """
    nan_result = {f: np.nan for f in W_FIELDS}
    path = cm1_dir / f'cm1out_{file_idx:06d}_reduced.nc'
    if not path.exists():
        path = cm1_dir / f'cm1out_{file_idx:06d}.nc'
    if not path.exists():
        return nan_result

    z_idx, y_idx, x_idx = np.where(selected)
    with xr.open_dataset(path) as ds:
        w = ds['winterp'].squeeze().transpose('zh', 'yh', 'xh')
        if w.shape != selected.shape:
            raise RuntimeError(f'{path.name}: winterp is {w.shape} but the column mask is '
                               f'{selected.shape} -- not the same grid')
        w = w.isel(zh=slice(0, z_idx.max() + 1)).values     # read only up to the column top

    vals = w[z_idx, y_idx, x_idx]
    if not np.isfinite(vals).any():
        return nan_result
    return {'w_mean_ms': float(np.nanmean(vals)),
            'w_max_ms': float(np.nanmax(vals)),
            'w_p90_ms': float(np.nanpercentile(vals, 90))}


# =============================================================================
# PER-FRAME GEOMETRY
# =============================================================================

def collect_frame_metrics(runs):
    """One row per (member, frame): column geometry, plus in-column w if COMPUTE_W.

    Empty frames are kept with NaN metrics. Their count sets the mean_all
    denominator and is itself a scheme difference.
    """
    rows = []
    for run in runs:
        run_id, scheme, event = run['run_id'], run['scheme'], run['event']
        print(f'  {run_id} ...', end=' ', flush=True)

        zdr_df = pd.read_csv(run['zdr_path'])
        zdr_df = filter_zdr_by_persistence(zdr_df, MIN_CONSECUTIVE_FRAMES)
        valid_track_ids = set(zdr_df['track_id'].unique())

        if len(valid_track_ids) == 0:
            print('no persistent ZDR tracks — skipped')
            continue

        mask_ds = xr.open_dataset(run['mask_path'])
        ref_zh = mask_ds['zh'].values
        ref_xh = mask_ds['xh'].values
        ref_yh = mask_ds['yh'].values
        dz_spacing_km, dx_km, dy_km, voxel_volumes_km3 = build_grid_arrays(
            ref_zh, ref_xh, ref_yh)

        # Mask 'time' holds CM1 file numbers, not positions: the same time base as
        # the detection CSVs and the cm1out_NNNNNN file names.
        mask_times = mask_ds['time'].values
        n_w_missing = 0

        for pos, file_idx in enumerate(mask_times):
            mask_3d = mask_ds['track_id'].isel(time=pos).values
            m = voxel_set_metrics_from_mask(
                mask_3d, valid_track_ids, ref_zh, dz_spacing_km,
                dx_km, dy_km, voxel_volumes_km3)
            if COMPUTE_W:
                if np.isfinite(m['total_volume_km3']):
                    selected = np.isin(mask_3d, list(valid_track_ids)) & (mask_3d > 0)
                    w = column_w_metrics(selected, run['cm1_dir'], int(file_idx))
                    n_w_missing += int(np.isnan(w['w_mean_ms']))
                else:
                    w = {f: np.nan for f in W_FIELDS}      # no columns -> w undefined
                m.update(w)
            rows.append({
                'scheme': scheme, 'event': event, 'run_id': run_id,
                'file_index': int(file_idx),
                'has_columns': int(np.isfinite(m['total_volume_km3'])),
                **m,
            })

        mask_ds.close()
        gc.collect()
        print(f'{len(mask_times)} frames')
        if n_w_missing:
            print(f'    ⚠ w unavailable for {n_w_missing} frame(s) with columns '
                  f'(CM1 file missing in {run["cm1_dir"]})')

    return pd.DataFrame(rows)


def collapse_geometry_to_members(frame_df):
    """One row per member. Voxel-set fields get mean_all, mean_present and max;
    w fields get mean_present and max (definitions at GEOMETRY_PLOTS). All are
    stored, so the plotted statistic can be changed from the CSV alone."""
    out = []
    for (scheme, event, run_id), g in frame_df.groupby(['scheme', 'event', 'run_id']):
        n_total = len(g)
        n_present = int(g['has_columns'].sum())
        rec = {'scheme': scheme, 'event': event, 'run_id': run_id,
               'n_frames_total': n_total, 'n_frames_with_columns': n_present}
        for f in VOXEL_SET_FIELDS:
            vals = g[f].to_numpy(dtype=float)
            rec[f + '__mean_all'] = float(np.nansum(vals) / n_total) if n_total else np.nan
            rec[f + '__mean_present'] = (float(np.nanmean(vals))
                                         if n_present else np.nan)
            rec[f + '__max'] = float(np.nanmax(vals)) if n_present else np.nan
        for f in W_FIELDS:
            if f in g:
                vals = g[f].to_numpy(dtype=float)
                has = np.isfinite(vals).any()
                rec[f + '__mean_present'] = float(np.nanmean(vals)) if has else np.nan
                rec[f + '__max'] = float(np.nanmax(vals)) if has else np.nan
        out.append(rec)
    return pd.DataFrame(out)


# =============================================================================
# TLV METRICS
# =============================================================================

def collect_tlv_metrics(runs):
    """One row per member, pooled over its qualifying TLVs.

    Qualifying: longest consecutive run >= MIN_TLV_DURATION and not in
    EXCLUDE_TLVS; all rotation types. Wind and vorticity: mean or max over all
    TLV-minutes (rows; 1 output = 1 min). Duration: rows / n_TLVs, i.e. minutes
    present, so grace-period gaps are not counted. Members with no qualifying TLV
    get no row, so they are absent from TLV panels rather than plotted at 0.
    """
    rows = []
    for run in runs:
        run_id, scheme, event = run['run_id'], run['scheme'], run['event']
        tlv_df = pd.read_csv(run['tlv_path'])
        if len(tlv_df) == 0:
            print(f'  {run_id}: no TLV detections')
            continue

        qualifying = []
        for track_id, track in tlv_df.groupby('track_id'):
            if f'{run_id}_tlv{track_id}' in EXCLUDE_TLVS:
                continue
            if get_longest_consecutive_run(track) < MIN_TLV_DURATION:
                continue
            qualifying.append(track)

        if not qualifying:
            print(f'  {run_id}: no qualifying TLVs')
            continue

        pooled = pd.concat(qualifying, ignore_index=True)
        n_tlvs = len(qualifying)
        n_rows = len(pooled)

        rows.append({
            'scheme': scheme, 'event': event, 'run_id': run_id,
            'n_qualifying_tlvs': n_tlvs,
            'tlv_minutes_total': n_rows,
            'tlv_mean_duration_min': n_rows / n_tlvs,
            'tlv_mean_sfc_wspd_ms': float(pooled['mean_sfc_wspd_ms'].mean()),
            'tlv_max_sfc_wspd_ms': float(pooled['max_sfc_wspd_ms'].max()),
            'tlv_mean_abs_vorticity': float(pooled['mean_abs_vorticity'].mean()),
            'tlv_max_abs_vorticity': float(pooled['max_abs_vorticity'].max()),
        })
        print(f'  {run_id}: {n_tlvs} qualifying TLV(s), {n_rows} TLV-minutes')

    return pd.DataFrame(rows)


# =============================================================================
# PLOTTING
# =============================================================================

def plot_member_violin(member_df, column, title, unit, output_subdir, fname):
    """One violin per scheme, with a median bar and every member as a jittered dot.
    With 15-30 members the outline mostly reflects the kernel bandwidth, so the
    dots carry the information."""
    data, labels, colors, ns = [], [], [], []
    for scheme in ('2m', '3m'):
        vals = member_df.loc[member_df['scheme'] == scheme, column]
        vals = vals.to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        data.append(vals)
        labels.append(f'{scheme.upper()}\n(n={vals.size})')
        colors.append(COLORS[scheme])
        ns.append(vals.size)

    if not data:
        print(f'  ⚠ no finite data for {column} — skipped')
        return

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    pos = np.arange(1, len(data) + 1)

    parts = ax.violinplot(data, positions=pos, widths=0.65,
                          showmeans=False, showmedians=False, showextrema=False)
    for body, c in zip(parts['bodies'], colors):
        body.set_facecolor(c)
        body.set_alpha(0.25)
        body.set_edgecolor(c)
        body.set_linewidth(1.5)

    # Median bar
    for i, (vals, c) in enumerate(zip(data, colors)):
        med = float(np.median(vals))
        ax.hlines(med, pos[i] - 0.24, pos[i] + 0.24,
                  color=c, linewidth=2.5, zorder=4)

    # Member dots. Fixed seed: identical jitter every run.
    rng = np.random.default_rng(0)
    for i, (vals, c) in enumerate(zip(data, colors)):
        jitter = rng.uniform(-0.09, 0.09, size=vals.size)
        ax.scatter(pos[i] + jitter, vals, s=46, color=c, alpha=0.85,
                   edgecolors='white', linewidths=0.9, zorder=5)

    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=11, fontweight='bold')
    ax.set_ylabel(f'{title} ({unit})', fontweight='bold', fontsize=13)
    ax.set_title(f'{title} — per member (2m vs 3m)',
                 fontsize=12, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_subdir / fname, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f'  ✓ Saved: {fname}')


def plot_member_violin_by_event(member_df, column, title, unit, output_subdir, fname):
    """As plot_member_violin, grouped by event: [Tornadic: 2M | 3M]  [Non-tornadic: 2M | 3M].

    n is printed per violin, since members lacking this field are dropped per
    violin. Empty violins are omitted. Skipped if fewer than two events have
    data, since it would only repeat the pooled plot.
    """
    from matplotlib.transforms import blended_transform_factory

    present = list(pd.unique(member_df['event'].dropna()))
    events = [e for e in EVENT_ORDER if e in present] + sorted(e for e in present if e not in EVENT_ORDER)

    groups = []   # [(event, [(scheme, vals), ...]), ...]
    for ev in events:
        members = []
        for scheme in ('2m', '3m'):
            sel = (member_df['event'] == ev) & (member_df['scheme'] == scheme)
            vals = member_df.loc[sel, column].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                members.append((scheme, vals))
        if members:
            groups.append((ev, members))

    if len(groups) < 2:
        print(f'  – {column}: data for only one event — by-event plot skipped '
              f'(the pooled plot already shows it)')
        return

    GROUP_GAP = 0.9   # extra space between event groups, in violin widths
    fig, ax = plt.subplots(1, 1, figsize=(9.5, 6))
    rng = np.random.default_rng(0)   # fixed seed: reproducible jitter
    ticks, ticklabels, group_label_x = [], [], []

    x = 1.0
    for gi, (ev, members) in enumerate(groups):
        if gi:
            ax.axvline(x - 0.5 + GROUP_GAP / 2, color='0.75', linewidth=1, zorder=1)
            x += GROUP_GAP
        start = x
        for scheme, vals in members:
            c = COLORS[scheme]
            parts = ax.violinplot([vals], positions=[x], widths=0.65,
                                  showmeans=False, showmedians=False, showextrema=False)
            for body in parts['bodies']:
                body.set_facecolor(c)
                body.set_alpha(0.25)
                body.set_edgecolor(c)
                body.set_linewidth(1.5)
            ax.hlines(float(np.median(vals)), x - 0.24, x + 0.24,
                      color=c, linewidth=2.5, zorder=4)
            jitter = rng.uniform(-0.09, 0.09, size=vals.size)
            ax.scatter(x + jitter, vals, s=46, color=c, alpha=0.85,
                       edgecolors='white', linewidths=0.9, zorder=5)
            ticks.append(x)
            ticklabels.append(f'{scheme.upper()}\n(n={vals.size})')
            x += 1
        group_label_x.append(((start + x - 1) / 2, EVENT_LABELS.get(ev, ev)))

    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=11, fontweight='bold')
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for gx, label in group_label_x:
        ax.text(gx, -0.145, label, transform=trans, ha='center', va='top',
                fontsize=12, fontweight='bold')
    ax.set_xlim(0.4, x - 0.4)
    ax.set_ylabel(f'{title} ({unit})', fontweight='bold', fontsize=13)
    ax.set_title(f'{title} — per member, by environment (2m vs 3m)',
                 fontsize=12, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_subdir / fname, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f'  ✓ Saved: {BY_EVENT_SUBDIR}/{fname}')


# =============================================================================
# MAIN
# =============================================================================

def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print('FULL-DURATION PER-MEMBER VIOLINS — 2M vs 3M')
    print('=' * 70)
    print(f'  BASE_DIR : {BASE_DIR}')
    print(f'  ZDR dirs : {ZDR_DIR_GLOB}')
    print(f'  TLV dirs : {TLV_DIR_TEMPLATE}')
    print(f'  CM1 dirs : {Path(CM1_BASE_DIR) / CM1_DIR_TEMPLATE if COMPUTE_W else "(not read; COMPUTE_W = False)"}')
    print(f'  Output   : {out_dir}')
    print()
    print('  NOTE: EXCLUDE_ZDR_TRACKS is NOT applied in this script. Those')
    print('  entries are scoped to a single TLV genesis window and do not map')
    print('  to a full-run analysis. No ZDR column tracks are excluded here')
    print('  beyond the >=%d-consecutive-frame persistence filter.'
          % MIN_CONSECUTIVE_FRAMES)
    print('=' * 70)

    print('\n[1/4] Discovering runs')
    runs = discover_runs(BASE_DIR, MEMBER_FILTER)
    if len(runs) == 0:
        print('⚠ No runs found! Check BASE_DIR and the directory patterns '
              'at the top of this script.')
        return
    n2 = sum(1 for r in runs if r['scheme'] == '2m')
    n3 = sum(1 for r in runs if r['scheme'] == '3m')
    print(f'  Found {len(runs)} members ({n2} x 2m, {n3} x 3m)')

    print('\n[2/4] Per-frame column geometry (full run range)')
    frame_df = collect_frame_metrics(runs)
    if len(frame_df) == 0:
        print('⚠ No frame metrics collected.')
        return
    frame_csv = out_dir / 'frame_metrics.csv'
    frame_df.to_csv(frame_csv, index=False)
    print(f'  ✓ {len(frame_df)} frame rows -> {frame_csv}')

    print('\n[3/4] TLV metrics pooled over qualifying TLVs')
    tlv_df = collect_tlv_metrics(runs)

    geom_df = collapse_geometry_to_members(frame_df)
    if len(tlv_df):
        member_df = geom_df.merge(tlv_df, on=['scheme', 'event', 'run_id'], how='outer')
    else:
        member_df = geom_df
        print('  ⚠ no member had a qualifying TLV — TLV panels will be skipped')
    member_df = member_df.sort_values(['scheme', 'event', 'run_id']).reset_index(drop=True)

    member_csv = out_dir / 'member_summary.csv'
    member_df.to_csv(member_csv, index=False)
    print(f'  ✓ {len(member_df)} member rows -> {member_csv}')

    print('\n[4/4] Plots')
    column_plots = GEOMETRY_PLOTS + (W_PLOTS if COMPUTE_W else [])
    for field, stat, title, unit in column_plots:
        col = f'{field}__{stat}'
        plot_member_violin(member_df, col, title, unit, out_dir,
                           f'violin_{field}_{stat}.png')

    for col, title, unit in TLV_PLOTS:
        if col not in member_df.columns:
            continue
        plot_member_violin(member_df, col, title, unit, out_dir,
                           f'violin_{col}.png')

    print('\n  By environment (tornadic / non-tornadic)')
    by_event_dir = out_dir / BY_EVENT_SUBDIR
    by_event_dir.mkdir(parents=True, exist_ok=True)
    for field, stat, title, unit in column_plots:
        col = f'{field}__{stat}'
        plot_member_violin_by_event(member_df, col, title, unit, by_event_dir,
                                    f'violin_{field}_{stat}_by_event.png')
    for col, title, unit in TLV_PLOTS:
        if col not in member_df.columns:
            continue
        plot_member_violin_by_event(member_df, col, title, unit, by_event_dir,
                                    f'violin_{col}_by_event.png')

    print('\n' + '=' * 70)
    print('COMPLETE')
    print('=' * 70)
    print(f'  frame_metrics.csv   — {len(frame_df)} rows '
          f'(one per member per frame; every aggregation is recomputable '
          f'from this without reopening any .nc)')
    print(f'  member_summary.csv  — {len(member_df)} rows '
          f'(one per member; these are the violin dots)')
    print(f'  Output directory    — {out_dir}')


if __name__ == '__main__':
    main()

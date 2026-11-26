#!/usr/bin/env python
# coding: utf-8
"""
tlv_detection.py

Detect and track tornado-like vortices (TLVs) in CM1 supercell simulations.

Author: Morgan Siers
Associated publication: [citation to be added]

METHOD (each output time is processed independently, then linked by tracking)
  1. Pressure deficit: p' = prs - prs0 (perturbation from the base state).
  2. Coffer criterion: voxels with |zeta| >= VORTICITY_THRESHOLD and
     p' <= -PRESSURE_DEFICIT_THRESHOLD_PA are grouped into 26-connected regions.
     Regions less than MIN_VORTEX_DEPTH_KM deep (bottom face of the lowest cell
     to top face of the highest) are discarded.
  3. Search center: the |zeta|-weighted centroid of lowest-level points at or
     above the domain-wide STORM_VORTICITY_PERCENTILE of |zeta|. Frames where
     it is undefined are skipped and flagged in the mask file.
  4. Validation: a region is a TLV if it includes the lowest model level, its
     lowest-level centroid lies within TLV_SEARCH_RADIUS_KM of the search
     center, it has at least MIN_TLV_VOXELS voxels, and its maximum
     lowest-level wind speed is at least MIN_SFC_WINDSPEED_MS. Winds are
     uinterp/vinterp as stored, i.e. GRID-RELATIVE when the domain translates
     (imove = 1).
  5. Tracking: greedy nearest-neighbour matching of lowest-level centroids
     between consecutive frames, oldest tracks first, within
     TRACKING_CENTROID_MAX_DISTANCE_KM. A track ends after more than
     VOLUME_MAX_FRAMES_MISSING consecutive missed frames; unmatched TLVs start
     new tracks.

INPUTS
  <cm1-dir>/cm1out_NNNNNN_reduced.nc, else <cm1-dir>/cm1out_NNNNNN.nc, for every
  NNNNNN from --min-time to --max-time (a missing file stops the run).
  Required: coordinates xh, yh, zh (km) and time; variables zvort, prs, prs0,
  uinterp, vinterp.

OUTPUTS (in ./tlv_analysis_094_<run-id>/, or --output-dir)
  tlv_masks_<run-id>.nc
      track_id(time, zh, yh, xh), int16: 0 = no TLV, else the track ID.
      'time' is the file index NNNNNN. Per frame: frame_status (0 = processed,
      1 = skipped), search_center_x_km, search_center_y_km, model_time_s.
      All detection parameters (and UMOVE/VMOVE, if present) are global
      attributes.
  tlv_detections.csv
      One row per track per frame: frame (0-based position), file_number,
      track_id, voxels, sfc_centroid_x_km, sfc_centroid_y_km, height_km,
      mean_abs_vorticity, max_abs_vorticity, mean_sfc_wspd_ms, max_sfc_wspd_ms.
      height_km and the |zeta| statistics cover the WHOLE connected region,
      which can extend far above the surface vortex. Wind speeds are over the
      region's lowest-level voxels (grid-relative); max_sfc_wspd_ms is the
      value tested against MIN_SFC_WINDSPEED_MS.

USAGE
  python tlv_detection.py --cm1-dir /path/to/cm1_run --run-id 2m_torV2_n00 \\
      --min-time 45 --max-time 120 [--output-dir DIR] [--verbose]

REQUIREMENTS
  Python 3, numpy, scipy, pandas, xarray (with netCDF4 and dask)
"""

import os
import sys
import warnings
import argparse
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def extract_indices(coords):
    """Split an Nx3 (z, y, x) index array into three int arrays."""
    return (coords[:, 0].astype(int),
            coords[:, 1].astype(int),
            coords[:, 2].astype(int))

def calculate_surface_centroid(coords, xh, yh):
    """Horizontal centroid (km) of the region's lowest-level voxels.

    Used for the radius test and track matching, so position follows the
    surface vortex, not the deep region aloft. Returns NaN with no lowest-level
    voxels; callers check surface contact first.
    """
    z_idx, y_idx, x_idx = extract_indices(coords)
    sfc = z_idx == 0
    return (float(np.mean(xh[x_idx[sfc]])),
            float(np.mean(yh[y_idx[sfc]])))


def calculate_horizontal_distance(x1, y1, x2, y2):
    """Horizontal (2D) distance; works on floats or arrays."""
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)


def physical_height_extent(z_indices, zh, cell_dz_km):
    """Height (km) from the bottom face of the lowest occupied cell to the top
    face of the highest. (zh[max] - zh[min]) would be half a cell short at
    each end.
    """
    z_idx = np.asarray(z_indices).astype(int)
    z_min_idx = z_idx.min()
    z_max_idx = z_idx.max()
    return float((zh[z_max_idx] - zh[z_min_idx])
                 + cell_dz_km[z_min_idx] / 2
                 + cell_dz_km[z_max_idx] / 2)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Run settings (set from the command line in __main__)
CM1OUT_DIR = None
RUN_ID = None
OUTPUT_DIR = None
MIN_TIME_IDX = 45
MAX_TIME_IDX = 120
VERBOSE = False

# =============================================================================
# TUNABLE PARAMETERS
# =============================================================================

# Coffer criterion (voxel mask and depth filter)
PRESSURE_DEFICIT_THRESHOLD_PA = 800.0      # Pressure deficit threshold (Pa)
VORTICITY_THRESHOLD = 0.25                # Vorticity threshold (s^-1)
MIN_VORTEX_DEPTH_KM = 0.8               # Minimum region depth, face to face (km)

# TLV acceptance (applied to every region, every frame)
MIN_TLV_VOXELS = 15                        # Minimum TLV size (voxels)
MIN_SFC_WINDSPEED_MS = 29.0               # Minimum max surface wind speed for acceptance (~EF-0 at ~25m AGL). Note: CM1 lowest level is ~25m, not standard 10m; 29 m/s is a conservative EF-0 proxy at that height. Applied to uinterp/vinterp as stored, which are GRID-RELATIVE when the domain translates (imove = 1).
TLV_SEARCH_RADIUS_KM = 6.5                # Search radius around the search center (km)
STORM_VORTICITY_PERCENTILE = 99           # Lowest-level |zeta| percentile defining the search-center points

# Tracking
TRACKING_CENTROID_MAX_DISTANCE_KM = 4.0    # Maximum centroid distance for matching (km)
VOLUME_MAX_FRAMES_MISSING = 1              # Consecutive missed frames a track survives; a 2-frame gap starts a new track, so sputtering precursors are not bridged into one long-lived track

# =============================================================================
# DIAGNOSTIC OUTPUT
# =============================================================================

def vprint(*args, **kwargs):
    """Print only with --verbose (per-region and per-stage detail)."""
    if VERBOSE:
        print(*args, **kwargs)

# =============================================================================
# COFFER CRITERION
# =============================================================================

class CofferCriterionProcessor:
    """Pressure deficit and the depth-filtered Coffer voxel mask."""

    @staticmethod
    def calculate_pressure_deficit(cm1_data):
        """Add prs_def = prs - prs0 (Pa) to the dataset."""
        print("    Calculating pressure deficit...")

        cm1_data['prs_def'] = cm1_data['prs'] - cm1_data['prs0']
        cm1_data['prs_def'].attrs['long_name'] = "Pressure deficit"
        cm1_data['prs_def'].attrs['units'] = "Pa"

        return cm1_data

    @staticmethod
    def create_coffer_spatial_mask(cm1_data, time_idx, zvort, zh, cell_dz_km):
        """Boolean (zh, yh, xh) mask of Coffer voxels in regions at least
        MIN_VORTEX_DEPTH_KM deep.

        prs_def is transposed explicitly so the mask is indexed exactly like
        zvort, which arrives already in (zh, yh, xh) order.
        """
        prs_def = cm1_data['prs_def'].isel(time=time_idx).transpose('zh', 'yh', 'xh').values

        pressure_mask = prs_def <= -PRESSURE_DEFICIT_THRESHOLD_PA
        vorticity_mask = np.abs(zvort) >= VORTICITY_THRESHOLD

        combined_mask = pressure_mask & vorticity_mask

        # 26-connectivity (faces, edges and corners), so corner-touching voxels
        # form one vortex rather than several fragments.
        labeled_3d, num_regions = ndimage.label(combined_mask, structure=np.ones((3,3,3)))
        depth_qualified_regions = 0
        final_mask = np.zeros_like(combined_mask, dtype=bool)

        # Keep whole regions whose face-to-face depth reaches MIN_VORTEX_DEPTH_KM
        for region_id in range(1, num_regions + 1):
            region_mask = labeled_3d == region_id
            z_indices = np.unique(np.where(region_mask)[0])

            vertical_extent = physical_height_extent(z_indices, zh, cell_dz_km)

            if vertical_extent >= MIN_VORTEX_DEPTH_KM:
                final_mask |= region_mask
                depth_qualified_regions += 1

        total_voxels = np.sum(final_mask)

        vprint(f"    Coffer mask: {depth_qualified_regions} of {num_regions} regions >= "
               f"{MIN_VORTEX_DEPTH_KM} km deep, {total_voxels} voxels")

        return final_mask



# =============================================================================
# SEARCH CENTER
# =============================================================================

def calculate_tlv_search_center(zvort_3d, xh, yh):
    """|zeta|-weighted centroid (km) of lowest-level points with |zeta| at or
    above the domain-wide STORM_VORTICITY_PERCENTILE. Cyclonic and anticyclonic
    vorticity count equally.

    Returns (nan, nan) if the lowest level has no finite values; the caller
    skips the frame rather than falling back to the domain center. Raises if
    every selected point has zero vorticity.
    """
    surface_vorticity = np.abs(zvort_3d[0, :, :])

    if not np.any(np.isfinite(surface_vorticity)):
        return np.nan, np.nan

    threshold = np.nanpercentile(surface_vorticity, STORM_VORTICITY_PERCENTILE)
    strong_vort_mask = surface_vorticity >= threshold

    X, Y = np.meshgrid(xh, yh)
    weights = surface_vorticity[strong_vort_mask]
    if weights.sum() == 0:
        raise RuntimeError("Lowest-level |zeta| is zero at every selected point; "
                           "the search center is undefined")
    search_center_x = float(np.average(X[strong_vort_mask], weights=weights))
    search_center_y = float(np.average(Y[strong_vort_mask], weights=weights))

    return search_center_x, search_center_y


def get_tlv_search_bounds(center_x, center_y):
    """Circular search region: center (km) and radius TLV_SEARCH_RADIUS_KM."""
    bounds = {
        'center_x': center_x,
        'center_y': center_y,
        'radius': TLV_SEARCH_RADIUS_KM
    }

    vprint(f"    TLV search region: circle r={TLV_SEARCH_RADIUS_KM:.1f} km centered at ({center_x:.1f}, {center_y:.1f}) km")

    return bounds


# =============================================================================
# TRACKING
# =============================================================================

class TLVVolumeMemory:
    """One track: creation frame, last lowest-level centroid, missed frames."""

    def __init__(self, track_id, frame_idx):
        """New track; update_from_detection sets its centroid in the same frame."""
        self.track_id = track_id
        self.created_frame = frame_idx
        self.last_seen_frame = frame_idx
        self.frames_missing = 0
        self.active = True
        self.last_centroid = None

    def update_from_detection(self, coords, xh, yh, frame_idx):
        """Store the detection's lowest-level centroid; reset missed frames."""
        self.last_centroid = calculate_surface_centroid(coords, xh, yh)

        self.last_seen_frame = frame_idx
        self.frames_missing = 0

    def get_last_centroid(self):
        """Get the most recent surface centroid (x, y) in km"""
        return self.last_centroid

    def mark_frame_missing(self):
        """Count a missed frame; deactivate after more than
        VOLUME_MAX_FRAMES_MISSING in a row."""
        self.frames_missing += 1

        if self.frames_missing > VOLUME_MAX_FRAMES_MISSING:
            self.active = False

class TLVVolumeTracker:
    """Assigns track IDs and links TLVs across frames by centroid distance."""

    def __init__(self):
        self.volumes = {}
        self.next_track_id = 1

    def initialize_track(self, frame_idx):
        """Create a track and return its ID. The caller adds its detection to
        frame_detections so update_tracks sets its position this frame."""
        track_id = self.next_track_id
        self.next_track_id += 1

        volume = TLVVolumeMemory(track_id, frame_idx)
        self.volumes[track_id] = volume

        return track_id

    def get_active_tracks(self):
        return [tid for tid, vol in self.volumes.items() if vol.active]

    def match_regions_to_tracks(self, labeled_regions, max_distance_km):
        """Greedy nearest-neighbour matching of active tracks to regions.

        Oldest tracks first; each claims the nearest unclaimed region whose
        lowest-level centroid is within max_distance_km of the track's last
        centroid (ties go to the lower label_id). Regions must already be
        validated: an invalid region here could take a track's only match.

        labeled_regions : {label_id: (coords, sfc_centroid, ...)}; only [1] is read.
        Returns ({track_id: label_id}, set of claimed label_ids).
        """
        claimed_regions = set()
        matched_tracks = {}

        active = sorted(self.get_active_tracks(),
                       key=lambda tid: self.volumes[tid].created_frame)

        for track_id in active:
            last_centroid = self.volumes[track_id].get_last_centroid()

            best_match = None
            best_distance = max_distance_km

            for label_id, region in labeled_regions.items():
                if label_id in claimed_regions:
                    continue

                centroid = region[1]

                distance = calculate_horizontal_distance(
                    centroid[0], centroid[1],
                    last_centroid[0], last_centroid[1]
                )

                if distance < best_distance or (distance == best_distance and (best_match is None or label_id < best_match)):
                    best_match = label_id
                    best_distance = distance

            if best_match is not None:
                claimed_regions.add(best_match)
                matched_tracks[track_id] = best_match

        return matched_tracks, claimed_regions

    def update_tracks(self, detections, xh, yh, frame_idx):
        """Update matched tracks, then mark every other active track missed."""
        updated = set()

        for track_id, detection_data in detections.items():
            coords, vort_vals = detection_data

            if track_id in self.volumes:
                self.volumes[track_id].update_from_detection(
                    coords, xh, yh, frame_idx
                )
                updated.add(track_id)

        for track_id in list(self.volumes.keys()):
            if track_id not in updated and self.volumes[track_id].active:
                self.volumes[track_id].mark_frame_missing()

        return len(updated)

# =============================================================================
# TLV REGION EXTRACTION AND VALIDATION
# =============================================================================

def extract_and_label_coffer_regions(coffer_mask_3d, zvort_3d):
    """Label 26-connected regions of the Coffer mask.

    Returns {label_id: (coords, vort_vals)}: Nx3 (z, y, x) indices and signed zvort.
    """
    labeled, num_features = ndimage.label(coffer_mask_3d, structure=np.ones((3,3,3)))

    labeled_regions = {}

    for label_id in range(1, num_features + 1):
        coords = np.argwhere(labeled == label_id)

        z_idx, y_idx, x_idx = extract_indices(coords)
        vort_vals = zvort_3d[z_idx, y_idx, x_idx]

        labeled_regions[label_id] = (coords, vort_vals)

    return labeled_regions


def validate_tlv_region(coords, zh, vort_vals, xh, yh, search_bounds, cell_dz_km):
    """Per-region TLV checks, in order: lowest-level contact, search radius
    (lowest-level centroid), MIN_TLV_VOXELS. The wind check is applied by the
    caller.

    Depth is not re-tested as a rejection: create_coffer_spatial_mask already
    removed shallow regions, and one arriving here raises. search_bounds must
    have a finite center (main skips NaN-center frames).

    Returns (valid, reason, metrics, sfc_centroid); sfc_centroid is (x, y) km
    when valid, else None.
    """
    z_idx, _, _ = extract_indices(coords)

    center_x = search_bounds['center_x']
    center_y = search_bounds['center_y']
    radius = search_bounds['radius']

    z_min = zh[z_idx].min()

    # Check 1: lowest-level contact. Must run before the radius check: with no
    # lowest-level voxels the centroid is NaN, and NaN > radius is False.
    if not np.any(z_idx == 0):
        return False, f"elevated_no_surface_contact (z_min={z_min:.3f}km)", {}, None

    # Check 2: lowest-level centroid within the search radius
    centroid_x, centroid_y = calculate_surface_centroid(coords, xh, yh)
    distance_to_center = calculate_horizontal_distance(centroid_x, centroid_y, center_x, center_y)

    if distance_to_center > radius:
        return False, f"outside_search_radius ({distance_to_center:.2f}km > {radius:.2f}km)", {}, None

    # Check 3: minimum size
    if len(coords) < MIN_TLV_VOXELS:
        return False, f"too_small ({len(coords)} voxels)", {}, None

    # Tripwire, not a rejection: shallow regions were removed upstream
    if physical_height_extent(z_idx, zh, cell_dz_km) < MIN_VORTEX_DEPTH_KM:
        raise RuntimeError("A region shallower than MIN_VORTEX_DEPTH_KM reached "
                           "validation; the upstream depth filter is not being applied")

    # For --verbose logging
    metrics = {
        'voxels': len(coords),
        'max_vort': f"{np.max(np.abs(vort_vals)):.3f}",
        'dist_to_center_km': f"{distance_to_center:.2f}"
    }

    return True, "valid", metrics, (centroid_x, centroid_y)

def calculate_surface_wind_metrics(coords, usfc, vsfc):
    """Mean and max wind speed (m/s) over the region's lowest-level voxels.

    usfc, vsfc: lowest-level uinterp/vinterp (ny, nx) on the scalar grid, as
    stored (grid-relative when imove = 1). Returns NaN with no lowest-level
    voxels.
    """
    z_idx, y_idx, x_idx = extract_indices(coords)
    surface_mask = z_idx == 0

    if not np.any(surface_mask):
        return {
            'mean_sfc_wspd_ms': float('nan'),
            'max_sfc_wspd_ms':  float('nan'),
        }

    y_sfc = y_idx[surface_mask]
    x_sfc = x_idx[surface_mask]

    wspd = np.sqrt(usfc[y_sfc, x_sfc] ** 2 + vsfc[y_sfc, x_sfc] ** 2)

    return {
        'mean_sfc_wspd_ms': float(np.mean(wspd)),
        'max_sfc_wspd_ms':  float(np.max(wspd)),
    }

# =============================================================================
# MAIN TLV PIPELINE
# =============================================================================

def load_cm1_data():
    """Open the CM1 files for every index from MIN_TIME_IDX to MAX_TIME_IDX.

    Uses cm1out_NNNNNN_reduced.nc if present, else cm1out_NNNNNN.nc, and raises
    if an index has neither: tracking treats consecutive files as consecutive
    output times.

    Returns (cm1, grid_spacing, matched_indices): the concatenated dataset; a
    dict of dx, dy, dz, zh and per-cell thickness cell_dz_km (km); and the file
    index of each timestep.
    """
    print("Loading CM1 files...")

    expected_indices = list(range(MIN_TIME_IDX, MAX_TIME_IDX + 1))
    cm1_files = []
    matched_indices = []
    missing_cm1 = []

    for idx in expected_indices:
        reduced = os.path.join(CM1OUT_DIR, f'cm1out_{idx:06d}_reduced.nc')
        if os.path.exists(reduced):
            cm1_files.append(reduced)
            matched_indices.append(idx)
            continue

        full = os.path.join(CM1OUT_DIR, f'cm1out_{idx:06d}.nc')
        if os.path.exists(full):
            cm1_files.append(full)
            matched_indices.append(idx)
            continue

        missing_cm1.append(idx)

    if missing_cm1:
        raise FileNotFoundError(
            f"Missing {len(missing_cm1)} CM1 file(s) in {CM1OUT_DIR} for indices "
            f"{missing_cm1}. Tracking assumes consecutive files, so stopping.")

    print(f"\nFile matching results:")
    print(f"  Expected frames: {len(expected_indices)} (indices {MIN_TIME_IDX}-{MAX_TIME_IDX})")
    print(f"  Matched: {len(matched_indices)}")

    if not cm1_files:
        raise FileNotFoundError(
            f"No CM1 files found in {CM1OUT_DIR} for indices "
            f"{MIN_TIME_IDX}-{MAX_TIME_IDX}"
        )

    print(f"\nProcessing {len(matched_indices)} matched files")
    print(f"  Index range: {matched_indices[0]} to {matched_indices[-1]}")

    print(f"  First file: {os.path.basename(cm1_files[0])}")
    print(f"  Last file: {os.path.basename(cm1_files[-1])}")

    # combine='nested' keeps file order, so position t is matched_indices[t]
    # ('by_coords' would re-sort by time; main() checks that time increases).
    cm1 = xr.open_mfdataset(cm1_files, combine='nested', concat_dim='time', parallel=False)

    dx = np.mean(np.diff(cm1['xh'].values))
    dy = np.mean(np.diff(cm1['yh'].values))

    zh = cm1['zh'].values
    dz = np.diff(zh)

    # Per-cell thickness on the stretched grid: half the spacing to each
    # neighbour; the end cells use their single spacing.
    cell_dz_km = np.zeros(len(zh))
    cell_dz_km[0] = dz[0]
    for k in range(1, len(zh) - 1):
        cell_dz_km[k] = (dz[k - 1] + dz[k]) / 2
    cell_dz_km[-1] = dz[-1]

    print(f"Grid spacing: dx={dx*1000:.1f}m, dy={dy*1000:.1f}m")
    print(f"Vertical grid: {len(zh)} levels, dz range: {dz.min()*1000:.1f}m to {dz.max()*1000:.1f}m")

    grid_spacing = {
        'dx': dx,
        'dy': dy,
        'dz': dz,
        'zh': zh,
        'cell_dz_km': cell_dz_km,
    }

    return cm1, grid_spacing, matched_indices

def main():
    """Detect and track TLVs for one CM1 simulation and write the outputs."""
    print("="*80)
    print("STREAMLINED TLV DETECTION PIPELINE")
    print(f"Coffer Criterion + Surface-Based Detection")
    print("="*80)

    print(f"Coffer Criterion: |ζ|≥{VORTICITY_THRESHOLD}s⁻¹, ΔP≤-{PRESSURE_DEFICIT_THRESHOLD_PA}Pa, depth≥{MIN_VORTEX_DEPTH_KM}km")
    print(f"Detection: Connected component labeling on Coffer mask, ≥{MIN_TLV_VOXELS} voxels")
    print(f"  • Surface contact requirement: Must include lowest model level (z_idx=0)")
    print(f"  • Surface wind threshold: max wspd ≥ {MIN_SFC_WINDSPEED_MS} m/s (~EF-0 at ~25m AGL; grid-relative winds)")
    print(f"  • Grace period: {VOLUME_MAX_FRAMES_MISSING} frame(s) before track deactivation")
    print(f"Processing: {CM1OUT_DIR}")
    print(f"Run ID: {RUN_ID}")
    print("="*80)

    output_dir = OUTPUT_DIR or f'./tlv_analysis_094_{RUN_ID}'
    os.makedirs(output_dir, exist_ok=True)

    cm1, grid_spacing, matched_indices = load_cm1_data()
    dx = grid_spacing['dx']
    dy = grid_spacing['dy']
    dz = grid_spacing['dz']
    cell_dz_km = grid_spacing['cell_dz_km']

    coffer_processor = CofferCriterionProcessor()
    cm1 = coffer_processor.calculate_pressure_deficit(cm1)

    # Vorticity for all frames, plus coordinates, loaded into memory
    zvort_all = cm1['zvort'].transpose('time', 'zh', 'yh', 'xh').values
    xh = cm1['xh'].values
    yh = cm1['yh'].values
    zh = cm1['zh'].values
    ntimes = len(matched_indices)  # frame t is file matched_indices[t]

    if zvort_all.shape[0] != ntimes:
        raise RuntimeError(
            f"CM1 frame count mismatch: {zvort_all.shape[0]} timesteps loaded "
            f"vs {ntimes} matched files"
        )

    # Model time must increase with file number: genesis is defined downstream
    # by file_number, so stop if the two disagree.
    _time_vals = cm1['time'].values
    if not np.all(np.diff(_time_vals) > 0):
        raise RuntimeError(
            "CM1 time does not increase with file number, so frames cannot be "
            "labelled unambiguously by file_number"
        )
    # Model time in seconds (CM1 time may decode as timedelta)
    if np.issubdtype(_time_vals.dtype, np.timedelta64):
        model_time_s = _time_vals / np.timedelta64(1, 's')
    else:
        model_time_s = _time_vals.astype(np.float64)

    # Lowest-level (index 0, ~25 m) uinterp/vinterp, already on the scalar grid.
    # Used as stored, i.e. grid-relative when imove = 1; add umove/vmove here
    # for ground-relative winds.
    if not ('uinterp' in cm1 and 'vinterp' in cm1):
        # Without winds the wind gate cannot be applied; stop rather than
        # silently change the TLV definition.
        raise KeyError("uinterp/vinterp not found in the CM1 files; the surface "
                       "wind threshold (MIN_SFC_WINDSPEED_MS) cannot be applied")
    # Explicit transpose: on a square domain a y/x swap would not raise.
    usfc_all = cm1['uinterp'].isel(zh=0).transpose('time', 'yh', 'xh').values
    vsfc_all = cm1['vinterp'].isel(zh=0).transpose('time', 'yh', 'xh').values

    # Grid translation speed, recorded in the mask file (NaN if absent)
    grid_motion = {}
    for name in ('umove', 'vmove'):
        if name in cm1:
            grid_motion[name] = float(np.ravel(cm1[name].values)[0])
        elif name in cm1.attrs:
            grid_motion[name] = float(cm1.attrs[name])
        else:
            grid_motion[name] = float('nan')
    print(f"  Grid motion: umove={grid_motion['umove']}, vmove={grid_motion['vmove']} m/s "
          f"(surface winds are relative to this moving grid)")

    print(f"  Loaded {ntimes} timesteps into memory")

    volume_tracker = TLVVolumeTracker()

    detection_records = []

    # Outputs: track ID per voxel (0 = background); frame_status 0 = processed,
    # 1 = skipped (search center undefined)
    nz, ny, nx = len(zh), len(yh), len(xh)
    track_mask_all = np.zeros((ntimes, nz, ny, nx), dtype=np.int16)
    frame_status = np.zeros(ntimes, dtype=np.int8)
    search_center_x_all = np.full(ntimes, np.nan)
    search_center_y_all = np.full(ntimes, np.nan)

    # ==========================================================================
    # MAIN LOOP
    # ==========================================================================

    for t in range(ntimes):
        vprint(f"\n{'='*80}\nTLV FRAME {t} (file {matched_indices[t]})\n{'='*80}")

        zvort_3d = zvort_all[t]
        coffer_mask_3d = coffer_processor.create_coffer_spatial_mask(cm1, t, zvort_3d, zh, cell_dz_km)

        search_center_x, search_center_y = calculate_tlv_search_center(zvort_3d, xh, yh)
        search_center_x_all[t] = search_center_x
        search_center_y_all[t] = search_center_y

        search_bounds = get_tlv_search_bounds(search_center_x, search_center_y)

        frame_detections = {}
        n_regions = n_valid = 0   # for the one-line frame summary

        if np.isnan(search_center_x) or np.isnan(search_center_y):
            frame_status[t] = 1
            print(f"  file {matched_indices[t]:06d}: search center undefined - frame skipped")

            # Skipped frames still age every track
            volume_tracker.update_tracks({}, xh, yh, t)
            continue
        if not np.any(coffer_mask_3d):
            vprint("    No Coffer regions found - skipping detection")
        else:
            labeled_regions = extract_and_label_coffer_regions(
                coffer_mask_3d, zvort_3d
            )
            n_regions = len(labeled_regions)
            vprint(f"    Found {n_regions} connected Coffer regions")

            # ==================================================================
            # STAGE 0: validate every region (region checks + wind) before
            # matching. Matching sees only valid regions, so an invalid one
            # can't take a track's match and push the real TLV into a new
            # track (a false genesis).
            # ==================================================================
            vprint("\n  [STAGE 0: VALIDATE ALL REGIONS]")
            valid_regions = {}
            for label_id, (coords, vort_vals) in labeled_regions.items():
                valid, reason, metrics, sfc_xy = validate_tlv_region(
                    coords, zh, vort_vals, xh, yh, search_bounds, cell_dz_km)

                if valid:
                    wind_chk = calculate_surface_wind_metrics(
                        coords, usfc_all[t], vsfc_all[t])
                    # `not (x >= t)` so a NaN wind speed is rejected, not accepted
                    if not (wind_chk['max_sfc_wspd_ms'] >= MIN_SFC_WINDSPEED_MS):
                        valid = False
                        reason = (f"below_wind_threshold "
                                  f"({wind_chk['max_sfc_wspd_ms']:.2f} < "
                                  f"{MIN_SFC_WINDSPEED_MS} m/s)")

                if valid:
                    # slot 1 = lowest-level centroid, read by match_regions_to_tracks
                    valid_regions[label_id] = (coords, sfc_xy, vort_vals, metrics)
                else:
                    vprint(f"    ✗ REGION {label_id}: REJECT - {reason}")

            n_valid = len(valid_regions)
            vprint(f"    {n_valid}/{n_regions} regions passed validation")

            # ==================================================================
            # STAGE 1: match active tracks to valid regions
            # ==================================================================

            vprint("\n  [STAGE 1: MATCH EXISTING TRACKS TO REGIONS]")
            active_tracks = volume_tracker.get_active_tracks()

            if len(active_tracks) > 0:
                matched_tracks, claimed_regions = volume_tracker.match_regions_to_tracks(
                    valid_regions, TRACKING_CENTROID_MAX_DISTANCE_KM
                )

                vprint(f"    Matched {len(matched_tracks)}/{len(active_tracks)} tracks to regions")

                # An unmatched track is marked missed by update_tracks (grace period)
                for track_id, label_id in matched_tracks.items():
                    coords, sfc_xy, vort_vals, metrics = valid_regions[label_id]
                    frame_detections[track_id] = (coords, vort_vals)
                    vprint(f"    Track {track_id}: matched to region {label_id} | "
                           f"voxels={metrics['voxels']}, dist_to_center_km={metrics['dist_to_center_km']}")
            else:
                claimed_regions = set()
                vprint("    No active tracks to match")

            # ==================================================================
            # STAGE 2: unclaimed valid regions start new tracks
            # ==================================================================

            vprint(f"\n  [STAGE 2: DETECT NEW TLVs FROM UNCLAIMED REGIONS]")

            for label_id, (coords, sfc_xy, vort_vals, metrics) in valid_regions.items():
                if label_id in claimed_regions:
                    continue

                track_id = volume_tracker.initialize_track(t)
                frame_detections[track_id] = (coords, vort_vals)
                vprint(f"    ✓ NEW Track {track_id} from region {label_id}: "
                       f"{metrics['voxels']} voxels, max |ζ|={metrics['max_vort']}s⁻¹")

        # ======================================================================
        # UPDATE TRACKS AND RECORD DETECTIONS
        # ======================================================================

        volume_tracker.update_tracks(frame_detections, xh, yh, t)

        print(f"  file {matched_indices[t]:06d}: {n_regions} regions, {n_valid} valid, "
              f"{len(frame_detections)} TLVs, "
              f"{len(volume_tracker.get_active_tracks())} active tracks")

        # One CSV row and one set of mask voxels per track
        for track_id, detection_data in frame_detections.items():
            coords, vort_vals = detection_data

            z_idx, y_idx, x_idx = extract_indices(coords)
            sfc_centroid_x, sfc_centroid_y = calculate_surface_centroid(coords, xh, yh)
            wind_metrics = calculate_surface_wind_metrics(coords, usfc_all[t], vsfc_all[t])
            abs_vort = np.abs(vort_vals)

            if track_id > np.iinfo(np.int16).max:
                raise OverflowError(f"track ID {track_id} does not fit the int16 mask")
            # Distinct tracks come from distinct labels, so they never share a voxel
            track_mask_all[t, z_idx, y_idx, x_idx] = track_id

            detection_records.append({
                'frame': t,
                'file_number': matched_indices[t],
                'track_id': track_id,
                'voxels': len(coords),
                'sfc_centroid_x_km': float(sfc_centroid_x),
                'sfc_centroid_y_km': float(sfc_centroid_y),
                'height_km': float(physical_height_extent(z_idx, zh, cell_dz_km)),
                'mean_abs_vorticity': float(np.mean(abs_vort)),
                'max_abs_vorticity': float(np.max(abs_vort)),
                'mean_sfc_wspd_ms': wind_metrics['mean_sfc_wspd_ms'],
                'max_sfc_wspd_ms':  wind_metrics['max_sfc_wspd_ms'],
            })

    print("\n" + "="*80)
    print("SAVING TLV RESULTS")
    print("="*80)

    # Explicit columns so a member with no detections still writes a header-only
    # CSV. Must match the record keys above.
    _DETECTION_COLUMNS = ['frame', 'file_number', 'track_id', 'voxels',
                          'sfc_centroid_x_km', 'sfc_centroid_y_km', 'height_km',
                          'mean_abs_vorticity', 'max_abs_vorticity',
                          'mean_sfc_wspd_ms', 'max_sfc_wspd_ms']
    detections_df = pd.DataFrame(detection_records, columns=_DETECTION_COLUMNS)

    # Self-check: every detection's voxel count in the mask must equal its CSV row
    check_frames = np.unique(detections_df['frame']).astype(int) if len(detections_df) else []
    for t in check_frames:
        frame_mask = track_mask_all[t]
        ids, counts = np.unique(frame_mask[frame_mask > 0], return_counts=True)
        in_mask = dict(zip(ids.tolist(), counts.tolist()))
        rows = detections_df[detections_df['frame'] == t]
        in_csv = dict(zip(rows['track_id'].tolist(), rows['voxels'].tolist()))
        if in_mask != in_csv:
            raise RuntimeError(f"Mask and CSV disagree at frame {t} "
                               f"(file {matched_indices[t]}): mask {in_mask} vs CSV {in_csv}")
    if np.any(track_mask_all[frame_status == 1]):
        raise RuntimeError("Mask has TLV voxels in a skipped frame")
    print("Self-check passed: mask voxel counts match the CSV")

    detections_csv = os.path.join(output_dir, 'tlv_detections.csv')
    detections_df.to_csv(detections_csv, index=False)
    print(f"TLV detections: {detections_csv}")

    # 3D track mask: mask.isel(time=t) indexes any CM1 variable at that frame
    mask_ds = xr.Dataset(
        {
            'track_id': (['time', 'zh', 'yh', 'xh'], track_mask_all),
            'frame_status': (['time'], frame_status),
            'search_center_x_km': (['time'], search_center_x_all),
            'search_center_y_km': (['time'], search_center_y_all),
            'model_time_s': (['time'], model_time_s),
        },
        coords={
            'time': np.array(matched_indices, dtype=np.int32),
            'zh': zh, 'yh': yh, 'xh': xh
        }
    )
    mask_ds['track_id'].attrs['description'] = 'TLV track ID per voxel (0 = background)'
    mask_ds['track_id'].attrs['units'] = 'dimensionless'
    mask_ds['frame_status'].attrs['description'] = ('0 = processed; 1 = skipped because the '
                                                    'search center was undefined')
    mask_ds['search_center_x_km'].attrs['description'] = (
        '|zeta|-weighted centroid of lowest-level points with |zeta| >= its domain-wide '
        'STORM_VORTICITY_PERCENTILE percentile; NaN on skipped frames')
    mask_ds['search_center_x_km'].attrs['units'] = 'km'
    mask_ds['search_center_y_km'].attrs['description'] = mask_ds['search_center_x_km'].attrs['description']
    mask_ds['search_center_y_km'].attrs['units'] = 'km'
    mask_ds['model_time_s'].attrs['description'] = 'CM1 model time of each file'
    mask_ds['model_time_s'].attrs['units'] = 's'
    mask_ds['time'].attrs['description'] = 'CM1 output file index NNNNNN'

    # Provenance: every uppercase module-level setting except paths and VERBOSE
    # becomes a global attribute, so the file records how it was made.
    mask_ds.attrs['run_id'] = str(RUN_ID)
    mask_ds.attrs['source_script'] = os.path.basename(__file__)
    mask_ds.attrs['created'] = pd.Timestamp.now().isoformat()
    mask_ds.attrs['method'] = ('Coffer criterion (|zeta| and pressure deficit) with depth filter, '
                               'surface-based validation, and surface-centroid tracking')
    _skip = {'CM1OUT_DIR', 'OUTPUT_DIR', 'VERBOSE'}
    _g = globals()
    for _name in sorted(n for n in _g if n.isupper() and n not in _skip
                        and isinstance(_g[n], (int, float, str))):
        _val = _g[_name]
        mask_ds.attrs[_name] = int(_val) if isinstance(_val, bool) else _val  # NetCDF has no boolean type

    mask_ds.attrs['GRID_SPACING_DX_KM'] = float(dx)
    mask_ds.attrs['GRID_SPACING_DY_KM'] = float(dy)
    mask_ds.attrs['GRID_SPACING_DZ_MIN_KM'] = float(dz.min())
    mask_ds.attrs['GRID_SPACING_DZ_MAX_KM'] = float(dz.max())
    mask_ds.attrs['GRID_SPACING_DZ_MEAN_KM'] = float(dz.mean())
    mask_ds.attrs['UMOVE_MS'] = grid_motion['umove']
    mask_ds.attrs['VMOVE_MS'] = grid_motion['vmove']
    mask_ds.attrs['SURFACE_WIND_FRAME'] = ('grid-relative: uinterp/vinterp as stored; add '
                                           'UMOVE_MS/VMOVE_MS for ground-relative')
    mask_ds['track_id'].encoding = {'dtype': 'int16', 'zlib': True, 'complevel': 4,
                                    'chunksizes': (1, nz, ny, nx)}
    mask_path = os.path.join(output_dir, f'tlv_masks_{RUN_ID}.nc')
    mask_ds.to_netcdf(mask_path)
    mask_ds.close()
    print(f"TLV masks: {mask_path}")
    del track_mask_all

    print(f"\n✓ TLV analysis complete!")
    print(f"Frames processed: {int(np.sum(frame_status == 0))} of {ntimes} "
          f"({int(np.sum(frame_status == 1))} skipped: search center undefined)")
    print(f"TLV detections (track-frames): {len(detections_df)}")
    print(f"Tracks: {detections_df['track_id'].nunique()}")
    print(f"Output directory: {output_dir}")

    cm1.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TLV detection and tracking for one CM1 simulation')
    parser.add_argument('--cm1-dir', type=str, required=True,
                       help='Path to the CM1 output directory for one run')
    parser.add_argument('--run-id', type=str, required=True,
                       help='Run identifier for output naming (e.g., 2m_torV2_n00)')
    parser.add_argument('--min-time', type=int, default=45,
                       help='First CM1 file index to process (default: 45)')
    parser.add_argument('--max-time', type=int, default=120,
                       help='Last CM1 file index to process (default: 120)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory (default: ./tlv_analysis_094_<run-id>)')
    parser.add_argument('--verbose', action='store_true',
                       help='Print per-region accept/reject reasons and per-stage detail')

    args = parser.parse_args()

    # Command-line values override the module-level run settings
    CM1OUT_DIR = args.cm1_dir.rstrip('/') + '/'
    RUN_ID = args.run_id
    MIN_TIME_IDX = args.min_time
    MAX_TIME_IDX = args.max_time
    OUTPUT_DIR = args.output_dir
    VERBOSE = args.verbose

    print(f"\n{'='*80}")
    print(f"TLV BATCH PROCESSING")
    print(f"{'='*80}")
    print(f"CM1 Directory: {CM1OUT_DIR}")
    print(f"Run ID: {RUN_ID}")
    print(f"Time Range: {MIN_TIME_IDX} to {MAX_TIME_IDX}")
    print(f"{'='*80}\n")

    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

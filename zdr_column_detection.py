#!/usr/bin/env python
# coding: utf-8
"""
zdr_column_detection.py

Detect and track ZDR columns in CM1 supercell simulations, using CR-SIM synthetic
polarimetric radar output paired with the CM1 model fields.

Author: Morgan Siers
Associated publication: [citation to be added]

METHOD (applied independently at each model output time, then linked by tracking)
  1. Storm centre. The w-weighted centroid of grid points at model level
     STORM_TRACKING_W_LEVEL (the low-level updraft) with w at or above that level's
     domain-wide STORM_TRACKING_W_PERCENTILE-th percentile.
  2. Search region. A square box of half-width ZDR_COLUMN_SEARCH_RADIUS_KM about the
     storm centre, below MAX_HEIGHT_KM, intersected with a -40 to 0 C gate on local or
     base-state temperature (see TEMPERATURE_CRITERION).
  3. Cores. 6-connected regions of ZDR >= ZDR_CORE_THRESHOLD below
     MAX_CORE_DETECTION_HEIGHT_KM containing at least MIN_CORE_REGION_VOXELS voxels.
  4. Growth. Seeded region growing from each core into ZDR >= ZDR_GROWTH_THRESHOLD
     inside the search region. A newly added voxel may seed further growth only if
     every in-bounds 6-connected neighbour also meets the growth threshold, which
     keeps growth from creeping along thin filaments.
  5. Validation. A grown object is kept only if it
       - has at least MIN_COLUMN_VOXELS voxels,
       - contains ZDR >= ZDR_CORE_THRESHOLD material spanning at least
         MIN_CORE_HEIGHT_KM vertically,
       - is at least MIN_COLUMN_HEIGHT_KM tall,
       - is no wider than MAX_HORIZONTAL_EXTENT_KM,
       - has its geometric centroid within ZDR_COLUMN_SEARCH_RADIUS_KM (horizontal
         distance) of the storm centre, and
       - has a 75th-percentile vertical velocity of at least W_P75_THRESHOLD_MS.
  6. Merging. Validated objects that share any voxel, or that are separated by at
     most MERGE_MAX_VERTICAL_GAP_LEVELS levels with facing ends within
     MAX_MERGE_DISTANCE_KM horizontally, are merged (transitively) into one column.
  7. Tracking. Greedy nearest-neighbour matching of ZDR-weighted centroids between
     consecutive frames (horizontal jump < VOLUME_CENTROID_MAX_JUMP_KM). A track
     survives up to VOLUME_MAX_FRAMES_MISSING consecutive frames without a match;
     after that it ends, and a later detection there starts a new track ID.

INPUTS
  <cm1-dir>/cm1out_NNNNNN_reduced.nc (or <cm1-dir>/cm1out_NNNNNN.nc)
      CM1 output with coordinates xh, yh, zh (km or m) and time, and variables
      th, prs, winterp. th0 and prs0 are also required when
      TEMPERATURE_CRITERION = 'environmental'.
  <cm1-dir>/crsim/out/crsimout_NNNNNN.nc
      CR-SIM output for the same time, with variable Zdr on dims (nz, ny, nx).
      Coordinates are copied from the paired CM1 file.
  Files are paired by the six-digit index NNNNNN, for --min-time <= NNNNNN <= --max-time.
  Indices missing either file are skipped and reported.

OUTPUTS  (written to ./zdr_simplified_analysis{VOXELF|ENVTEMPF}_<run-id>/)
  column_masks_<run-id>.nc
      track_id(time, zh, yh, xh), int16: 0 = no column, otherwise the track ID.
      The 'time' coordinate holds the file index NNNNNN. Every scalar module-level
      parameter is stored as a global attribute.
  detections_<run-id>.csv
      One row per track per frame: frame (0-based position in the processed
      sequence), file_index, track_id, voxels, temperature_criterion.
  Column properties (volume, footprint, height, ...) are meant to be computed from
  the mask, so every downstream quantity is derived from the same voxel set.

USAGE
  python zdr_column_detection.py --cm1-dir /path/to/cm1_run --run-id 2m_torV2_n00 \\
      --min-time 45 --max-time 120

REQUIREMENTS
  Python 3, numpy, scipy, pandas, xarray (with netCDF4 and dask), metpy
"""

import os
import sys
import glob
import re
import warnings
import argparse
import gc
import numpy as np
import pandas as pd
import xarray as xr

from scipy import ndimage
from dataclasses import dataclass
from typing import Tuple, List, Dict

# MetPy is required: temperature gates the search region, so there is no ungated fallback
from metpy.calc import temperature_from_potential_temperature
from metpy.units import units

warnings.filterwarnings("ignore", category=RuntimeWarning) #all-NaN slices and empty means are handled explicitly
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================================
# RUN CONFIGURATION (set from the command line in __main__)
# ============================================================================
CM1OUT_DIR = None    # --cm1-dir
CRSIM_SUBDIR = None  # <cm1-dir>/crsim/out
RUN_ID = None        # --run-id, used in output names
MIN_CRSIM_IDX = 45   # --min-time: first file index to process
MAX_CRSIM_IDX = 120  # --max-time: last file index to process


# ============================================================================
# DETECTION PARAMETERS
# ============================================================================
ZDR_CORE_THRESHOLD = 2.0     # dB; minimum ZDR for core voxels
ZDR_GROWTH_THRESHOLD = 1.25  # dB; minimum ZDR for voxels added by growth
MIN_CORE_REGION_VOXELS = 20  # minimum voxels in a core region

MIN_COLUMN_VOXELS = 30       # minimum voxels in a grown column
W_P75_THRESHOLD_MS = 4.5     # m/s; minimum 75th-percentile w over the column's voxels (p75, not
                             # the mean, so weak edge voxels can't drag a strongly ascending
                             # column below threshold)

VOLUME_MAX_FRAMES_MISSING = 2      # frames a track may go undetected and keep its ID
VOLUME_CENTROID_MAX_JUMP_KM = 5.0  # km; maximum centroid displacement between frames for a match
ZDR_COLUMN_SEARCH_RADIUS_KM = 9.0  # km; search half-width, and acceptance radius, about the storm centre
MAX_MERGE_DISTANCE_KM = 3.0        # km; maximum horizontal separation of facing fragment ends for a merge

MAX_HEIGHT_KM = 8.0                 # km; top of the search region
MAX_CORE_DETECTION_HEIGHT_KM = 6.0  # km; cores must lie below this height
MAX_HORIZONTAL_EXTENT_KM = 13.5     # km; maximum horizontal extent of a column
MIN_COLUMN_HEIGHT_KM = 0.5          # km; minimum vertical extent of a column

MIN_CORE_HEIGHT_KM = 0.25  # km; minimum vertical span of the column's ZDR >= ZDR_CORE_THRESHOLD material


# Level for the storm-centre centroid (~50 m AGL on the study grid; check the per-frame
# "Updraft center at X km" printout on other grids). Only the centroid's position is
# used: rigid-lid suppression scales near-surface w by roughly the same factor
# everywhere, which leaves a weighted mean unchanged, so the horizontal pattern of
# low-level ascent still locates the storm.
STORM_TRACKING_W_LEVEL = 2

# Points at STORM_TRACKING_W_LEVEL with w at or above this percentile of ALL w at that
# level (full domain, ascent and descent alike) enter the storm-centre centroid.
STORM_TRACKING_W_PERCENTILE = 90


MERGE_MAX_VERTICAL_GAP_LEVELS = 1 # fragments may be separated by at most this many empty model levels

# 6-connectivity (face neighbours only) for core labelling and region growing;
# excluding edge and corner neighbours prevents diagonal leakage between features
STRUCT_6_CONNECTED = np.array([
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
], dtype=bool)

CRSIM_ZDR = 'Zdr' # CR-SIM differential reflectivity variable
CRSIM_PATTERN_REGEX = re.compile(r'crsimout_(\d{6}).nc$') # file index from CR-SIM file names


# Fallback search region (km), used only for a frame whose updraft centroid cannot be
# computed. Set to the analysis subdomain containing the storm.
FULL_DOMAIN_X_MIN = 85.0
FULL_DOMAIN_X_MAX = 110.0
FULL_DOMAIN_Y_MIN = 95.0
FULL_DOMAIN_Y_MAX = 117.0


TEMP_MIN_C = -40.0  # C; temperature gate for the search region
TEMP_MAX_C = 0.0

#Temperature criterion gating the search region (and so region growing):
#  'local'         - pointwise T from th/prs. Admits only genuinely supercooled voxels,
#                    but the column base follows the perturbed 0 C surface, which
#                    bulges upward inside warm updrafts.
#  'environmental' - fixed level band from the base-state sounding (th0/prs0). The
#                    conventional definition (enhancement above the environmental 0 C
#                    level); reproducible from radar plus a sounding, so it transfers
#                    to observations.
#Bidirectional: relative to 'local' it ADDS warm updraft voxels above the environmental
#0 C level and REMOVES subfreezing cold-pool voxels below it ([SPATIAL_MASK] logs both).
TEMPERATURE_CRITERION = 'environmental'

#Vertical snapping for the environmental band: 'edge' includes a level only if its
#whole cell lies inside the band (conservative); 'center' if its centre does, matching
#how the local criterion evaluates T at scalar points.
ENV_LEVEL_RULE = 'edge'

#Sanity band for the diagnosed environmental freezing height (km).
ENV_FREEZE_SANITY_KM = (1.0, 8.0)

if TEMPERATURE_CRITERION not in ('local', 'environmental'):
    raise ValueError(
        f"TEMPERATURE_CRITERION must be 'local' or 'environmental', "
        f"got {TEMPERATURE_CRITERION!r}")
if ENV_LEVEL_RULE not in ('edge', 'center'):
    raise ValueError(
        f"ENV_LEVEL_RULE must be 'edge' or 'center', got {ENV_LEVEL_RULE!r}")



# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def extract_indices(coords):
    """(z, y, x) integer index arrays from an (n, 3) array of [z, y, x] indices."""
    return (coords[:, 0].astype(int),
            coords[:, 1].astype(int),
            coords[:, 2].astype(int))


def coords_to_km(coords, zh, xh, yh):
    """Physical (z, x, y) coordinates in km of an (n, 3) array of [z, y, x] indices."""
    z_idx, y_idx, x_idx = extract_indices(coords)
    return zh[z_idx], xh[x_idx], yh[y_idx]


def calculate_centroid(coords, zh, xh, yh, weights=None):
    """(cx, cy, cz) centroid in km, as Python floats, of an (n, 3) array of [z, y, x]
    indices: ZDR-weighted if weights are given (tracking, merging), geometric otherwise
    (storm proximity). Averaging is done in km, not in index space."""
    z_coords, x_coords, y_coords = coords_to_km(coords, zh, xh, yh)

    if weights is not None:
        cx = float(np.average(x_coords, weights=weights))
        cy = float(np.average(y_coords, weights=weights))
        cz = float(np.average(z_coords, weights=weights))
    else:
        cx = float(np.mean(x_coords))
        cy = float(np.mean(y_coords))
        cz = float(np.mean(z_coords))

    return cx, cy, cz


def horizontal_distance(point1, point2):
    """Horizontal (2D Euclidean) distance in km between two (x, y) points."""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


def physical_height_extent(z_indices, zh, cell_dz_km):
    """
    Height in km from the bottom face of the lowest occupied cell to the top face of the
    highest. Centre-to-centre (zh[max] - zh[min]) misses half a cell at each end;
    cell_dz_km (thickness per level) adds it back on the stretched grid.
    """
    z_idx = np.asarray(z_indices).astype(int)
    z_min_idx = z_idx.min()
    z_max_idx = z_idx.max()
    return float((zh[z_max_idx] - zh[z_min_idx])
                 + cell_dz_km[z_min_idx] / 2
                 + cell_dz_km[z_max_idx] / 2)


class DiagnosticLogger: # console-logging helpers; holds no state
    def log_frame_start(self, frame_idx):
        print(f"\n{'='*80}")
        print(f"FRAME {frame_idx}")
        print(f"{'='*80}")

    def log_detection_stats(self, stage, **kwargs): # prints "[stage] key=value, key=value, ..."
        msg = f"  [{stage}] "
        for key, val in kwargs.items():
            msg += f"{key}={val}, "
        print(msg.rstrip(', '))

    def log_object_decision(self, obj_id, decision, reason, **metrics): # one ACCEPT/REJECT line per object, plus its metrics
        symbol = "✓" if decision == "ACCEPT" else "✗"
        print(f"    {symbol} Object {obj_id}: {decision} - {reason}")
        if metrics:
            metrics_str = ", ".join([f"{k}={v}" for k, v in metrics.items()])
            print(f"       {metrics_str}")


class CoreRegionDetector: # finds high-ZDR cores and grows columns from them


    @staticmethod
    def find_core_regions(zdr_3d, zh, spatial_mask_3d): # zdr_3d: (nz, ny, nx) ZDR; zh in km; spatial_mask_3d: (nz, ny, nx) bool, where searching is allowed
    # Returns one boolean mask per qualifying core region, in ascending label order.
    # Order sets growth order, hence temp_id assignment and track-matching precedence.

        core_height_mask = (zh <= MAX_CORE_DETECTION_HEIGHT_KM)[:, None, None] # broadcasts over (ny, nx)

        candidate_mask = (zdr_3d >= ZDR_CORE_THRESHOLD) & spatial_mask_3d & core_height_mask

        if not np.any(candidate_mask):
            print(f"    No core regions found with ZDR≥{ZDR_CORE_THRESHOLD} dB below {MAX_CORE_DETECTION_HEIGHT_KM}km")
            return []

        total_voxels = np.sum(candidate_mask)
        print(f"    Found {total_voxels} voxels ≥{ZDR_CORE_THRESHOLD} dB below {MAX_CORE_DETECTION_HEIGHT_KM}km")


        labeled, num_regions = ndimage.label(candidate_mask, structure=STRUCT_6_CONNECTED) # 6-connected component labelling
        print(f"    Labeled into {num_regions} connected regions")

        qualifying = [] # boolean mask per region that passes the size filter, in ascending label order

        for region_id in range(1, num_regions + 1): # label 0 is background
            region_mask = labeled == region_id
            n_voxels = np.sum(region_mask)

            if n_voxels < MIN_CORE_REGION_VOXELS:
                continue

            qualifying.append(region_mask)

        print(f"    Filtered to {len(qualifying)} regions with ≥{MIN_CORE_REGION_VOXELS} voxels")

        return qualifying

    @staticmethod
    def grow_from_core(core_mask, zdr_3d, allowed_region_mask, temperature_mask=None):
    # core_mask: one core from find_core_regions. allowed_region_mask: search region.
    # Returns the (n, 3) [z, y, x] indices of the grown object, or None if it is empty.

        if temperature_mask is not None:
            growth_mask = (zdr_3d >= ZDR_GROWTH_THRESHOLD) & allowed_region_mask & temperature_mask
        else:
            growth_mask = (zdr_3d >= ZDR_GROWTH_THRESHOLD) & allowed_region_mask


        def has_dense_neighborhood(z, y, x):
        # True if EVERY in-grid face neighbour has ZDR >= ZDR_GROWTH_THRESHOLD, judged on
        # the full ZDR field, not the search mask: the voxel is interior, not an edge.
        # Only such voxels may seed further growth.

            nz, ny, nx = zdr_3d.shape
            neighbors = [ # the six face neighbours
                (z-1, y, x),
                (z+1, y, x),
                (z, y-1, x),
                (z, y+1, x),
                (z, y, x-1),
                (z, y, x+1)
            ]

            for nz_coord, ny_coord, nx_coord in neighbors:

                if (nz_coord < 0 or nz_coord >= nz or
                    ny_coord < 0 or ny_coord >= ny or
                    nx_coord < 0 or nx_coord >= nx):
                    continue # neighbours outside the grid are not counted

                if not (zdr_3d[nz_coord, ny_coord, nx_coord] >= ZDR_GROWTH_THRESHOLD): #not (x >= t), not x < t, so NaN neighbours also disqualify
                    return False

            return True


        current_region = core_mask.copy() # every voxel in the object so far
        growth_seeds = core_mask.copy()   # voxels allowed to spawn further growth

        while True:



            candidates = ndimage.binary_dilation(growth_seeds, structure=STRUCT_6_CONNECTED, iterations=1) # one 6-connected step outward from the seeds
            new_voxels = candidates & growth_mask & ~current_region # eligible voxels not already in the object
            if not np.any(new_voxels):

                break


            new_voxel_coords = np.argwhere(new_voxels)
            dense_new_voxels = np.zeros_like(new_voxels, dtype=bool)

            for coord in new_voxel_coords:
                z, y, x = coord
                if has_dense_neighborhood(z, y, x):
                    dense_new_voxels[z, y, x] = True


            current_region = current_region | new_voxels # every eligible neighbour joins the object...


            growth_seeds = growth_seeds | dense_new_voxels # ...but only interior voxels become new seeds


            if not np.any(dense_new_voxels):
                break

        if not np.any(current_region):
            return None

        return np.argwhere(current_region)


class ColumnFragmentMerger: # decides whether two validated objects are pieces of one tilted or broken column


    def should_merge(self, frag1_coords, frag2_coords, xh, yh): # True if the two fragments should be merged

        #Done in LEVEL INDICES, not km: a one-level overlap has zero extent in km and would
        #be indistinguishable from no overlap.

        z1_idx, _, _ = extract_indices(frag1_coords)
        z2_idx, _, _ = extract_indices(frag2_coords)
        x1, y1 = xh[frag1_coords[:, 2].astype(int)], yh[frag1_coords[:, 1].astype(int)]
        x2, y2 = xh[frag2_coords[:, 2].astype(int)], yh[frag2_coords[:, 1].astype(int)]

        lo = max(z1_idx.min(), z2_idx.min()) #lowest level the two fragments could share
        hi = min(z1_idx.max(), z2_idx.max()) #highest level they could share

        vertical_gap_levels = max(0, lo - hi - 1) #levels missing between them; 0 when they touch or overlap

        if vertical_gap_levels > MERGE_MAX_VERTICAL_GAP_LEVELS:
            return False #too far apart vertically to be one column, so don't bother with horizontal distance

        #Pick one representative band per fragment: the levels where they face each other.
        #A tilted column leans, so measuring anywhere else exaggerates the separation.
        if hi >= lo: #they share at least one level -- compare within the shared band
            band1 = (z1_idx >= lo) & (z1_idx <= hi)
            band2 = (z2_idx >= lo) & (z2_idx <= hi)
        elif z1_idx.min() > z2_idx.max(): #fragment 1 sits entirely above fragment 2
            band1 = z1_idx == z1_idx.min() #bottom of the upper fragment
            band2 = z2_idx == z2_idx.max() #top of the lower fragment
        else: #fragment 1 sits entirely below fragment 2
            band1 = z1_idx == z1_idx.max() #top of the lower fragment
            band2 = z2_idx == z2_idx.min() #bottom of the upper fragment

        horiz_distance = horizontal_distance(
            (np.mean(x1[band1]), np.mean(y1[band1])),
            (np.mean(x2[band2]), np.mean(y2[band2]))
        )
        return horiz_distance <= MAX_MERGE_DISTANCE_KM


class StructuralAnalyzer: # validation tests applied to each grown object


    @staticmethod
    def find_vertical_core(coords, zdr_vals, zh, cell_dz_km):
    # coords: (n, 3) [z, y, x] indices of the object; zdr_vals: ZDR at those voxels.
    # Returns (True, None) if the object's core material is vertically extensive,
    # otherwise (False, reason).

        z_idx = extract_indices(coords)[0]
        core_z = z_idx[zdr_vals >= ZDR_CORE_THRESHOLD] # z indices of core-strength voxels

        #Every grown object contains its seed core (all ZDR >= ZDR_CORE_THRESHOLD), so an
        #empty core_z means the growth logic broke: fail loudly, not as a rejection.
        if core_z.size == 0:
            raise RuntimeError("Grown object contains no core-strength voxels; "
                               "it must contain its seed core by construction.")

        core_height = physical_height_extent(core_z, zh, cell_dz_km)
        #Span-based on purpose: a SHAPE test (vertically extensive, or a pancake?), so the full
        #span counts even when growth bridges two core patches through weaker material.

        if core_height < MIN_CORE_HEIGHT_KM:
            return False, f"insufficient core height ({core_height:.2f} < {MIN_CORE_HEIGHT_KM} km)"

        return True, None

    @staticmethod
    def check_storm_proximity(coords, zh, xh, yh, storm_metrics): # storm_metrics holds the updraft centroid for this frame

        centroid_x, centroid_y, centroid_z = calculate_centroid(coords, zh, xh, yh)  # geometric (unweighted)

        w_sfc_x = storm_metrics.get('w_sfc_x', np.nan) # low-level updraft centroid (level STORM_TRACKING_W_LEVEL)
        w_sfc_y = storm_metrics.get('w_sfc_y', np.nan)

        if np.isnan(w_sfc_x): # no updraft centroid this frame: the search already fell back to the full subdomain, so proximity is not enforced
            return True, np.nan

        distance = horizontal_distance((centroid_x, centroid_y), (w_sfc_x, w_sfc_y))
        return distance <= ZDR_COLUMN_SEARCH_RADIUS_KM, distance


@dataclass
class Track:

    track_id: int
    birth_frame: int # frame (0-based position) in which the track was created

    centroid: Tuple[float, float, float] # ZDR-weighted (x, y, z) in km of the latest detection


    current_coords: np.ndarray = None # (n, 3) [z, y, x] indices of the latest detection


    last_seen_frame: int = None # most recent frame with a matched detection
    frames_missing: int = 0     # consecutive frames without a match

    def __post_init__(self):

        if self.last_seen_frame is None:
            self.last_seen_frame = self.birth_frame

    def update(self, coords, zdr_vals, zh, xh, yh, frame_idx): # record a detection matched to this track

        self.current_coords = coords

        # Calculate ZDR-weighted centroid for stable tracking
        cx, cy, cz = calculate_centroid(coords, zh, xh, yh, weights=zdr_vals)

        self.centroid = (cx, cy, cz)
        self.last_seen_frame = frame_idx
        self.frames_missing = 0

    def mark_missing(self): # called by update_tracks for a live track with no match this frame

        self.frames_missing += 1

    def distance_to(self, detection_centroid: Tuple[float, float, float]) -> float: # horizontal distance to an (x, y, z) centroid

        return horizontal_distance(
            (self.centroid[0], self.centroid[1]),
            (detection_centroid[0], detection_centroid[1])
        )

    def is_alive(self) -> bool: # a track survives up to VOLUME_MAX_FRAMES_MISSING consecutive unmatched frames

        return self.frames_missing <= VOLUME_MAX_FRAMES_MISSING



def match_detections_to_tracks(tracks: Dict[int, Track], # detections: {det_id: (coords, zdr_vals)} for this frame
                                detections: Dict,
                                zh, xh, yh,
                                max_distance_km: float = None) -> Tuple[Dict, List]:
    # Greedy nearest-neighbour matching on ZDR-weighted centroids: candidate pairs within
    # max_distance_km are taken closest-first, each track and detection used at most once.
    # Returns ({track_id: (coords, zdr_vals)}, [unmatched (coords, zdr_vals), ...]).

    if max_distance_km is None:
        max_distance_km = VOLUME_CENTROID_MAX_JUMP_KM


    detection_list = list(detections.items())
    detection_centroids = {}
    for det_id, (coords, zdr_vals) in detection_list:
        centroid = calculate_centroid(coords, zh, xh, yh, weights=zdr_vals)
        detection_centroids[det_id] = centroid


    candidates = []
    for track_id, track in tracks.items(): # every track here is alive: dead ones are deleted at the end of each frame
        for det_id, det_centroid in detection_centroids.items():
            dist = track.distance_to(det_centroid)
            if dist < max_distance_km:
                candidates.append((track_id, det_id, dist))


    candidates.sort(key=lambda x: x[2]) # closest pairs first


    matched_tracks = set()
    matched_detections = set()
    matched = {}

    for track_id, det_id, dist in candidates:
        if track_id not in matched_tracks and det_id not in matched_detections: # one-to-one matching
            matched[track_id] = detections[det_id]
            matched_tracks.add(track_id)
            matched_detections.add(det_id)


    unmatched = [] # detections that start new tracks, in detection order
    for det_id in detections.keys():
        if det_id not in matched_detections:
            unmatched.append(detections[det_id])

    return matched, unmatched


def update_tracks(tracks: Dict[int, Track], # matched: {track_id: (coords, zdr_vals)} from match_detections_to_tracks
                  matched: Dict,
                  zh, xh, yh,
                  frame_idx) -> Tuple[int, int]:
    # Updates matched tracks, ages every other live track, and deletes tracks that have
    # been missing too long. Called with an empty `matched` on frames with no detections.
    # Returns (number updated, number deleted).

    updated_ids = set()


    for track_id, (coords, zdr_vals) in matched.items():
        tracks[track_id].update(coords, zdr_vals, zh, xh, yh, frame_idx)
        updated_ids.add(track_id)


    for track_id, track in tracks.items():
        if track_id not in updated_ids and track.is_alive():
            track.mark_missing()


    dead_tracks = [tid for tid, track in tracks.items() if not track.is_alive()]
    for tid in dead_tracks:
        del tracks[tid]

    return len(updated_ids), len(dead_tracks)


def create_new_tracks(unmatched_detections: List, # [(coords, zdr_vals), ...] from match_detections_to_tracks
                      zh, xh, yh,
                      frame_idx,
                      next_track_id: int) -> Tuple[Dict[int, Track], int]:
    # Starts one track per unmatched detection, assigning consecutive IDs from next_track_id.
    # Returns ({track_id: Track}, updated next_track_id).

    new_tracks = {}


    for coords, zdr_vals in unmatched_detections:


        track = Track(
            track_id=next_track_id,
            birth_frame=frame_idx,
            centroid=(0.0, 0.0, 0.0) #dummy value, overwritten by update() below
        )


        track.update(coords, zdr_vals, zh, xh, yh, frame_idx)
        new_tracks[next_track_id] = track
        next_track_id += 1

    return new_tracks, next_track_id


def find_updraft_region_center(w_2d, xh, yh, level_height_km, threshold_percentile):
    # w_2d: (yh, xh) w slice. Returns the w-weighted centroid of points with w at or above
    # the threshold_percentile-th percentile of the whole slice (all points, full domain,
    # not the search box), or (nan, nan) if none is usable. Only the position is used.

    if w_2d is None or not np.any(np.isfinite(w_2d)):
        return np.nan, np.nan

    threshold = np.nanpercentile(w_2d, threshold_percentile)
    mask = w_2d >= threshold

    if not np.any(mask):
        return np.nan, np.nan

    X, Y = np.meshgrid(xh, yh)
    weights = w_2d[mask]

    try:
        centroid_x = np.average(X[mask], weights=weights) # stronger ascent pulls the centroid toward it
        centroid_y = np.average(Y[mask], weights=weights)
    except ZeroDivisionError: #degenerate field (weights sum to zero); fall back to the full-domain search box
        return np.nan, np.nan

    print(f"    Updraft center at {level_height_km:.2f} km: ({centroid_x:.2f}, {centroid_y:.2f})")

    return centroid_x, centroid_y


def get_search_bounds(storm_center_x, storm_center_y):
    # Square box about the low-level updraft centroid. Growth is confined to the box, but
    # acceptance uses a circle of the same radius (check_storm_proximity), so the corners
    # are deliberately available for growth, not acceptance. Without a centroid, the full
    # analysis subdomain is searched instead.

    if np.isnan(storm_center_x):
        return {
            'x_min': FULL_DOMAIN_X_MIN, 'x_max': FULL_DOMAIN_X_MAX,
            'y_min': FULL_DOMAIN_Y_MIN, 'y_max': FULL_DOMAIN_Y_MAX,
        }

    radius = ZDR_COLUMN_SEARCH_RADIUS_KM

    return {
        'x_min': storm_center_x - radius,
        'x_max': storm_center_x + radius,
        'y_min': storm_center_y - radius,
        'y_max': storm_center_y + radius,
        }


def ensure_km_coords(ds):
    # Converts xh/yh/zh from m to km when they are in m (any value > 1000).

    ds2 = ds.copy()
    for coord in ('xh', 'yh', 'zh'):
        if coord in ds2.coords:
            vals = ds2[coord].values
            if vals.size and np.nanmax(vals) > 1000.0:
                ds2 = ds2.assign_coords({coord: ds2[coord] / 1000.0})
    return ds2

def environmental_level_band(cm1, zh):
    """
    Diagnose the -40..0 C environmental band from CM1's base-state sounding. The base
    state is horizontally homogeneous, so the band is a fixed range of model levels.
    Returns a 1D boolean mask over zh (km) and a dict of diagnostics. th0/prs0 are
    converted with their own unit attributes; temperatures are handled in C.

    Raises rather than falling back: a domain-median or pointwise substitute would be a
    third criterion masquerading as this one.
    """
    for name in ('th0', 'prs0'):
        if name not in cm1:
            raise RuntimeError(
                f"FATAL: TEMPERATURE_CRITERION='environmental' requires the CM1 "
                f"base-state variable '{name}', which is absent. No fallback is "
                f"used because a substitute would silently be a different "
                f"criterion.")

    def profile(name):
        arr = np.squeeze(np.asarray(cm1[name].values))
        if arr.ndim > 1:
            # open_mfdataset may stack a time dimension; the base state must not
            # vary with time, so verify that before collapsing it.
            arr2 = np.moveaxis(arr, list(arr.shape).index(len(zh)), 0)
            arr2 = arr2.reshape(len(zh), -1)
            if not np.allclose(arr2, arr2[:, :1], rtol=0, atol=1e-6, equal_nan=True):
                raise RuntimeError(
                    f"FATAL: base-state '{name}' varies across the non-vertical "
                    f"dimensions. It must be a single unperturbed sounding.")
            arr = arr2[:, 0]
        if arr.shape != (len(zh),):
            raise RuntimeError(
                f"FATAL: base-state '{name}' has shape {arr.shape}, expected "
                f"({len(zh)},) to match the vertical grid.")
        return arr

    th0 = profile('th0')
    prs0 = profile('prs0')

    t_c = temperature_from_potential_temperature(
        prs0 * units(cm1['prs0'].attrs.get('units', 'Pa')),
        th0 * units(cm1['th0'].attrs.get('units', 'K')),
    ).magnitude - 273.15

    #Soundings needn't be monotonic (inversions, stratospheric warming); what matters is
    #that the 0 C edge is unambiguous, i.e. crossed exactly once (-40 C is handled below).
    def crossing_indices(target_c):
        """Indices k where the profile crosses target_c between level k and k+1."""
        s = np.sign(t_c - target_c)
        s[s == 0] = 1.0   #an exact hit belongs to the level below, not both
        return np.where(np.diff(s) != 0)[0]

    def interp_at(k, target_c):
        frac = (target_c - t_c[k]) / (t_c[k + 1] - t_c[k])
        return float(zh[k] + frac * (zh[k + 1] - zh[k]))

    zero_x = crossing_indices(TEMP_MAX_C)
    if zero_x.size == 0:
        raise RuntimeError(
            f"FATAL: base-state profile never crosses {TEMP_MAX_C} C within the "
            f"model column (range {t_c.min():.1f} to {t_c.max():.1f} C).")
    if zero_x.size > 1:
        heights = ', '.join(f'{interp_at(k, TEMP_MAX_C):.3f}' for k in zero_x)
        raise RuntimeError(
            f"FATAL: base-state profile crosses {TEMP_MAX_C} C at {zero_x.size} "
            f"heights ({heights} km). 'The freezing level' is ambiguous, so an "
            f"environmental gate cannot be defined for this sounding.")
    z_freeze = interp_at(int(zero_x[0]), TEMP_MAX_C)

    lo, hi = ENV_FREEZE_SANITY_KM
    if not (lo <= z_freeze <= hi):
        raise RuntimeError(
            f"FATAL: diagnosed environmental 0 C level {z_freeze:.3f} km is "
            f"outside the sanity band {lo}-{hi} km.")

    #The -40 C ceiling may be re-crossed in the warming stratosphere: use the FIRST
    #crossing above the freezing level (top of the supercooled layer), report the rest.
    cold_x = [int(k) for k in crossing_indices(TEMP_MIN_C) if zh[k] >= z_freeze]
    if not cold_x:
        raise RuntimeError(
            f"FATAL: base-state profile never crosses {TEMP_MIN_C} C above the "
            f"freezing level (min T aloft {t_c[zh >= z_freeze].min():.1f} C).")
    z_cold = interp_at(cold_x[0], TEMP_MIN_C)
    n_extra_cold = len(cold_x) - 1

    #Every level strictly inside the band must be within -40..0 C; the mask below relies
    #on it, so verify rather than assume.
    inside = (zh > z_freeze) & (zh < z_cold)
    if np.any(inside) and not np.all((t_c[inside] <= TEMP_MAX_C) &
                                     (t_c[inside] >= TEMP_MIN_C)):
        raise RuntimeError(
            "FATAL: base-state profile leaves the -40..0 C range inside the "
            "diagnosed band; the environmental band is not contiguous.")

    # Cell edges by the midpoint convention also used for cell_dz_km in main().
    edges = np.empty(len(zh) + 1)
    edges[1:-1] = (zh[:-1] + zh[1:]) / 2.0
    edges[0] = zh[0] - (zh[1] - zh[0]) / 2.0
    edges[-1] = zh[-1] + (zh[-1] - zh[-2]) / 2.0

    if ENV_LEVEL_RULE == 'edge':
        band = (edges[:-1] >= z_freeze) & (edges[1:] <= z_cold)
    else:
        band = (zh >= z_freeze) & (zh <= z_cold)

    if not np.any(band):
        raise RuntimeError(
            f"FATAL: no model level falls inside the environmental band "
            f"{z_freeze:.3f}-{z_cold:.3f} km under rule '{ENV_LEVEL_RULE}'.")

    ks = np.where(band)[0]
    alt_band = ((zh >= z_freeze) & (zh <= z_cold) if ENV_LEVEL_RULE == 'edge'
                else (edges[:-1] >= z_freeze) & (edges[1:] <= z_cold))
    alt_ks = np.where(alt_band)[0]

    return band, {
        'z_freeze_km': z_freeze,
        'z_minus40_km': z_cold,
        'rule': ENV_LEVEL_RULE,
        'k_first': int(ks[0]),
        'k_last': int(ks[-1]),
        'z_first': float(zh[ks[0]]),
        'z_last': float(zh[ks[-1]]),
        'edge_first': float(edges[ks[0]]),
        'n_levels': int(band.sum()),
        'alt_k_first': int(alt_ks[0]) if alt_ks.size else None,
        'alt_z_first': float(zh[alt_ks[0]]) if alt_ks.size else None,
        'alt_n_levels': int(alt_band.sum()),
        'n_extra_cold_crossings': n_extra_cold,
        't_surface_c': float(t_c[0]),
        't_min_c': float(t_c.min()),
    }


def calculate_temperature(cm1):
    # Temperature gates the search region, so it is required. Missing inputs or a failed
    # calculation raise rather than returning None, which would silently produce an ungated run.

    missing = [v for v in ('th', 'prs') if v not in cm1]
    if missing:
        raise RuntimeError(
            f"FATAL: CM1 output is missing {missing}; temperature cannot be computed, "
            f"and the temperature gate cannot be applied.")

    print("Calculating temperature from potential temperature...")
    temp = xr.full_like(cm1["th"], fill_value=np.nan) # same dims and coords as th
    temp.attrs['long_name'] = "Temperature"
    temp.attrs['units'] = "K"

    temp_calc = temperature_from_potential_temperature(
        cm1.prs.values * units(cm1.prs.attrs.get('units', 'Pa')),
        cm1.th.values * units(cm1.th.attrs.get('units', 'K'))
    )
    temp.values = temp_calc.magnitude # K, units stripped

    print(f"Temperature range: {np.nanmin(temp.values)-273.15:.1f} to {np.nanmax(temp.values)-273.15:.1f} °C")

    return temp

def build_crsim_dataset(crsim_paths, cm1_paths):
    # Opens each CR-SIM file, gives it the coordinates and time of its paired CM1 file,
    # and concatenates along time in the order given (the matched-index order).

    ds_list = []

    for i, (crpath, cm1path) in enumerate(zip(crsim_paths, cm1_paths)):
        print(f"Processing pair {i+1}/{len(crsim_paths)}: {os.path.basename(crpath)}")

        ds = xr.open_dataset(crpath)[[CRSIM_ZDR]] # only ZDR is used; loading every CR-SIM field would multiply memory


        try:
            ds = ds.rename_dims({'nx': 'xh', 'ny': 'yh', 'nz': 'zh'}) # CR-SIM dimension names -> CM1 names
        except Exception:
            pass

        cm1_single = xr.open_dataset(cm1path)

        if 'time' in cm1_single.coords:
            cm1_time_val = np.asarray(cm1_single['time'].values).item()
        else:
            raise RuntimeError(f"CM1 file missing time coordinate")


        coord_map = {} # coordinates copied from the paired CM1 file
        for c in ('xh', 'yh', 'zh'):
            if c in cm1_single.coords:
                coord_map[c] = cm1_single[c].values

        missing_coords = {'xh', 'yh', 'zh'} - set(coord_map)
        if missing_coords: #otherwise xarray silently uses 0..N-1 indices for those dims: shape-correct, physically meaningless
            raise RuntimeError(
                f"CM1 file {cm1path} is missing coordinate(s) {sorted(missing_coords)}; "
                f"CR-SIM output cannot be georeferenced"
            )

        ds = ds.assign_coords(coord_map)


        if 'time' not in ds.dims and 'time' not in ds.coords: # stamp the CM1 time onto the CR-SIM frame
            ds = ds.expand_dims({'time': np.array([cm1_time_val])})
        else:
            if 'time' in ds.coords and ds.sizes.get('time', 0) == 1:
                ds = ds.assign_coords(time=('time', np.array([cm1_time_val])))

        ds = ensure_km_coords(ds)
        cm1_single.close()

        ds_list.append(ds)

    return xr.concat(ds_list, dim='time', data_vars='minimal',
                    coords='minimal', compat='override')

def merge_detection_objects(detection_list, xh, yh, zh):
    # detection_list: [(det_id, coords, zdr_vals), ...] for one merge group.
    # Returns (det_id to keep, merged coords, merged zdr_vals).

    raw_coords = np.vstack([coords for det_id, coords, zdr_vals in detection_list])
    raw_zdr = np.concatenate([zdr_vals for det_id, coords, zdr_vals in detection_list])

    # Deduplicate voxels shared by independently grown fragments, which would otherwise be
    # counted once per fragment. Duplicate rows carry identical ZDR (same zdr_3d), so the
    # first occurrence is kept; return_index avoids NumPy 2.0.0's return_inverse change.
    unique_coords, first_idx = np.unique(raw_coords, axis=0, return_index=True) # rows are sorted lexicographically by (z, y, x)
    unique_zdr = raw_zdr[first_idx]

    n_dupes = len(raw_coords) - len(unique_coords)
    if n_dupes > 0:
        print(f"    Dedup: removed {n_dupes} duplicate voxels from merge "
              f"({len(raw_coords)} → {len(unique_coords)})")

    all_coords = unique_coords
    all_zdr_vals = unique_zdr

    # Calculate merged weighted centroid
    merged_centroid = calculate_centroid(all_coords, zh, xh, yh, weights=all_zdr_vals)

    # Keep the ID of the fragment whose centroid is closest to the merged centroid,
    # i.e. the dominant fragment, rather than simply the lowest ID
    min_dist = float('inf')
    best_det_id = None

    for det_id, coords, zdr_vals in detection_list:
        det_centroid = calculate_centroid(coords, zh, xh, yh, weights=zdr_vals)
        dist = horizontal_distance(
            (merged_centroid[0], merged_centroid[1]),
            (det_centroid[0], det_centroid[1])
        )
        if dist < min_dist:
            min_dist = dist
            best_det_id = det_id

    print(f"    Preserving detection {best_det_id} (closest to merged centroid) from {len(detection_list)} merged fragments")
    return best_det_id, all_coords, all_zdr_vals

def shares_voxels(coords_a, coords_b):
    """
    True if two fragments share any (z, y, x) voxel. Such fragments are one physical
    object by construction, whatever should_merge's distance test decides.
    """
    combined = np.vstack([coords_a, coords_b])
    n_unique = len(np.unique(combined, axis=0))
    return n_unique < len(coords_a) + len(coords_b)


def apply_vertical_fragment_merger(validated_detections, zh, xh, yh):
    """
    Merge validated detections that share a voxel (shares_voxels) or are tilted or
    vertically gapped fragments of one column (ColumnFragmentMerger.should_merge).
    Merging is transitive (union-find): A~B and B~C make one column.
    """
    if len(validated_detections) <= 1:
        return validated_detections

    fragment_merger = ColumnFragmentMerger()


    detection_list = list(validated_detections.items())
    n = len(detection_list)

    parent = {i: i for i in range(n)} # union-find: each detection starts in its own group

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py


    for i in range(n): # each unordered pair is tested once
        for j in range(i + 1, n):
            det_id_i, (coords_i, zdr_vals_i) = detection_list[i]
            det_id_j, (coords_j, zdr_vals_j) = detection_list[j]

            overlap = shares_voxels(coords_i, coords_j)
            tilt_merge = fragment_merger.should_merge(coords_i, coords_j, xh, yh)
            if overlap or tilt_merge:
                union(i, j)
                reason = "shared voxels" if overlap else "tilt/gap proximity"
                print(f"    Vertical merger: detections {det_id_i} and {det_id_j} should merge ({reason})")


    groups = {} # root index -> member indices
    for i in range(n):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)


    merged_detections = {}

    for group_indices in groups.values(): # singletons pass through unchanged; groups are merged
        if len(group_indices) == 1:

            idx = group_indices[0]
            det_id, (coords, zdr_vals) = detection_list[idx]
            merged_detections[det_id] = (coords, zdr_vals)
        else:

            print(f"  Merging {len(group_indices)} detections based on vertical structure")
            group_detections = []
            for idx in group_indices:
                det_id, (coords, zdr_vals) = detection_list[idx]
                group_detections.append((det_id, coords, zdr_vals))

            merged_id, merged_coords, merged_zdr_vals = merge_detection_objects(
                group_detections, xh, yh, zh
            )
            merged_detections[merged_id] = (merged_coords, merged_zdr_vals)

    return merged_detections
def main():


    print("="*80)
    print("ZDR COLUMN DETECTION AND TRACKING")
    print("Seeded region growing from ZDR cores | fragment merging | centroid tracking")
    print("="*80)


    print(f"Detection: ZDR≥{ZDR_CORE_THRESHOLD}dB cores → {ZDR_GROWTH_THRESHOLD}dB growth")
    print(f"Quality: ≥{MIN_COLUMN_VOXELS} voxels, p75(w)≥{W_P75_THRESHOLD_MS} m/s")
    print(f"Tracking: {VOLUME_MAX_FRAMES_MISSING} frame memory, {VOLUME_CENTROID_MAX_JUMP_KM}km max jump")
    print(f"Output: detections CSV + track-ID mask NetCDF")
    print(f"Processing: {CM1OUT_DIR}")
    print(f"Run ID: {RUN_ID}")
    print("="*80)


    #Output directory is derived from the criterion, so switching criteria cannot
    #overwrite the other criterion's output for the same RUN_ID.
    RUN_TAG = 'VOXELF' if TEMPERATURE_CRITERION == 'local' else 'ENVTEMPFTEST'
    output_dir = f'./zdr_simplified_analysis{RUN_TAG}_{RUN_ID}'
    os.makedirs(output_dir, exist_ok=True)


    crsim_files = sorted(glob.glob(os.path.join(CRSIM_SUBDIR, 'crsimout_*.nc')))

    # Build lookup of CRSIM files by index
    crsim_by_index = {}
    for f in crsim_files:
        m = CRSIM_PATTERN_REGEX.search(os.path.basename(f))
        if not m:
            continue
        idx = int(m.group(1))
        if MIN_CRSIM_IDX <= idx <= MAX_CRSIM_IDX:
            crsim_by_index[idx] = f

    if not crsim_by_index:
        raise FileNotFoundError(f"No CR-SIM files found for indices {MIN_CRSIM_IDX}-{MAX_CRSIM_IDX}")

    print(f"Found {len(crsim_by_index)} CR-SIM files in range {MIN_CRSIM_IDX}-{MAX_CRSIM_IDX}")

    # Check ALL expected indices from MIN to MAX
    expected_indices = list(range(MIN_CRSIM_IDX, MAX_CRSIM_IDX + 1))
    cm1_files = []
    crsim_matched = []
    matched_indices = []
    missing_crsim = []
    missing_cm1 = []

    print(f"Checking all {len(expected_indices)} expected frames...")

    for idx in expected_indices:
        crsim_path = crsim_by_index.get(idx)
        if not crsim_path:
            missing_crsim.append(idx)
            continue

        # Check for CM1 file - try multiple patterns
        cm1_path = None

        # Try pattern 1: cm1out_{idx:06d}_reduced.nc
        candidates = glob.glob(os.path.join(CM1OUT_DIR, f'cm1out_{idx:06d}_reduced.nc'))
        if candidates:
            cm1_path = candidates[0]
        else:
            # Try pattern 2: cm1out_{idx:06d}.nc
            fallback = os.path.join(CM1OUT_DIR, f'cm1out_{idx:06d}.nc')
            if os.path.exists(fallback):
                cm1_path = fallback

        if not cm1_path:
            missing_cm1.append(idx)
            continue

        # Both files exist: record the pair
        cm1_files.append(cm1_path)
        crsim_matched.append(crsim_path)
        matched_indices.append(idx)

    print(f"\nFile matching results:")
    print(f"  Expected frames: {len(expected_indices)} (indices {MIN_CRSIM_IDX}-{MAX_CRSIM_IDX})")
    print(f"  Matched pairs: {len(matched_indices)}")

    if missing_crsim:
        print(f"  ⚠️  Missing CR-SIM files: {len(missing_crsim)} frames")
        if len(missing_crsim) <= 10:
            print(f"      Indices: {missing_crsim}")
        else:
            print(f"      First 5: {missing_crsim[:5]}, Last 5: {missing_crsim[-5:]}")

    if missing_cm1:
        print(f"  ⚠️  Missing CM1 files: {len(missing_cm1)} frames")
        if len(missing_cm1) <= 10:
            print(f"      Indices: {missing_cm1}")
        else:
            print(f"      First 5: {missing_cm1[:5]}, Last 5: {missing_cm1[-5:]}")

    if not cm1_files: # file numbering is not assumed to be contiguous, so pairs are tracked explicitly
        raise FileNotFoundError("No matching CM1/CRSIM file pairs found")

    print(f"\nProcessing {len(matched_indices)} matched pairs")
    print(f"  Index range: {matched_indices[0]} to {matched_indices[-1]}")
    if len(matched_indices) < len(expected_indices):
        print(f"  ⚠️  WARNING: Processing {len(expected_indices) - len(matched_indices)} fewer frames than expected!")
        print(f"              Output will have gaps in frame numbering")


    print("Opening CM1 files...")
    cm1 = xr.open_mfdataset(cm1_files, combine='by_coords', parallel=False) # stacked along time

    #Vertical velocity must be CM1's 'winterp' (w interpolated to the scalar grid). It locates
    #the storm centre and drives the p75(w) acceptance gate, so its absence is fatal.
    if 'winterp' not in cm1:
        raise RuntimeError(
            "FATAL: CM1 output has no 'winterp' variable. Vertical velocity on the "
            "scalar grid is required for storm tracking and the updraft gate.")
    print("Found vertical velocity variable: 'winterp'")

    cm1 = ensure_km_coords(cm1)


    temp = calculate_temperature(cm1) # raises on failure
    cm1["temp"] = temp
    temp_min_k = TEMP_MIN_C + 273.15
    temp_max_k = TEMP_MAX_C + 273.15
    print("Temperature filtering enabled")

    print("Building CR-SIM dataset...")
    crsim = build_crsim_dataset(crsim_matched, cm1_files)

    # Load every frame into memory as (time, zh, yh, xh) numpy arrays
    zdr_all = crsim[CRSIM_ZDR].transpose('time', 'zh', 'yh', 'xh').values
    temp_all = cm1['temp'].transpose('time', 'zh', 'yh', 'xh').values
    w_all = cm1['winterp'].transpose('time', 'zh', 'yh', 'xh').values

    xh = crsim['xh'].values
    yh = crsim['yh'].values
    zh = crsim['zh'].values

    #CM1 fields (w, T) are used with these CR-SIM coordinates. build_crsim_dataset copies
    #them from CM1, but verify: a mismatch would silently displace the storm centre.
    for _coord_name, _crsim_vals in (('xh', xh), ('yh', yh), ('zh', zh)):
        if not np.array_equal(cm1[_coord_name].values, _crsim_vals):
            raise RuntimeError(
                f"CM1 and CR-SIM '{_coord_name}' coordinates differ; "
                f"model and radar fields are not on a common grid"
            )

    ntimes = len(matched_indices) #matched_indices[t] is the authority for frame identity

    if zdr_all.shape[0] != ntimes: #a short radar array would silently pair ZDR with the wrong frame's w/T and file_index
        raise RuntimeError(
            f"CR-SIM/CM1 frame count mismatch: {zdr_all.shape[0]} radar frames "
            f"loaded vs {ntimes} matched pairs"
        )

    #Matching counts is not matching ORDER: CR-SIM keeps matched-index order (xr.concat),
    #CM1 is sorted by time (open_mfdataset). Each CR-SIM frame carries its CM1 time, so the
    #axes must agree element-for-element or zdr_all[t] and w_all[t] are different frames.
    if not np.array_equal(crsim['time'].values, cm1['time'].values):
        raise RuntimeError(
            "CR-SIM and CM1 time axes are not in the same order; "
            "radar and model frames would be mispaired"
        )

    # free file handles now that the data are loaded
    crsim.close()
    del crsim
    print(f"  Loaded {ntimes} timesteps, closed CR-SIM files")

    #Environmental temperature band, diagnosed once from the base-state sounding.
    #Horizontally homogeneous by construction, so it is a fixed set of levels.
    env_band = env_info = None
    if TEMPERATURE_CRITERION == 'environmental':
        env_band, env_info = environmental_level_band(cm1, zh)
        print(f"  Environmental gate: 0C at {env_info['z_freeze_km']:.3f} km, "
              f"-40C at {env_info['z_minus40_km']:.3f} km")
        print(f"    rule: {env_info['rule']}-based "
              f"({'whole voxel inside band' if env_info['rule'] == 'edge' else 'cell centre inside band'})")
        print(f"    levels included: k={env_info['k_first']}..{env_info['k_last']} "
              f"({env_info['z_first']:.3f} - {env_info['z_last']:.3f} km), "
              f"n={env_info['n_levels']}")
        print(f"    first included level lower edge: {env_info['edge_first']:.3f} km")
        if env_info['n_extra_cold_crossings']:
            print(f"    note: profile re-crosses {TEMP_MIN_C} C "
                  f"{env_info['n_extra_cold_crossings']} more time(s) higher up "
                  f"(stratospheric); the lowest crossing was used")
        print(f"    ({'center' if env_info['rule'] == 'edge' else 'edge'}-based rule "
              f"would start at k={env_info['alt_k_first']}, "
              f"z={env_info['alt_z_first']:.3f} km, n={env_info['alt_n_levels']})")

    print("  Calculating grid spacing...")
    dx_km = np.mean(np.diff(xh)) # mean absorbs floating-point roundoff in the coordinates
    dy_km = np.mean(np.diff(yh))

    # Spacing between vertical levels (length nz - 1); the vertical grid may be stretched
    dz_spacing_km = np.diff(zh)

    # Cell thickness per level (used by physical_height_extent): half the spacing to each
    # neighbour; the bottom and top levels take the full spacing to their one neighbour
    cell_dz_km = np.zeros(len(zh))
    cell_dz_km[0] = dz_spacing_km[0]
    for k in range(1, len(zh) - 1):
        cell_dz_km[k] = (dz_spacing_km[k-1] + dz_spacing_km[k]) / 2
    cell_dz_km[-1] = dz_spacing_km[-1]

    print(f"  Grid spacing: dx={dx_km:.3f} km, dy={dy_km:.3f} km")
    print(f"  Vertical spacing: dz_min={dz_spacing_km.min():.3f} km, dz_max={dz_spacing_km.max():.3f} km")



    logger = DiagnosticLogger()
    tracks = {}
    next_track_id = 1
    structural_analyzer = StructuralAnalyzer()
    core_detector = CoreRegionDetector()


    detection_records = []

    # 3D mask array: each voxel stores its track ID (0 = background)
    nz, ny, nx = len(zh), len(yh), len(xh)
    track_mask_all = np.zeros((ntimes, nz, ny, nx), dtype=np.int16)

    for t in range(ntimes): # t is the array position; matched_indices[t] is the file index
        logger.log_frame_start(t)


        print("  [STORM TRACKING]")


        storm_center_x, storm_center_y = find_updraft_region_center(
            w_all[t, STORM_TRACKING_W_LEVEL],
            xh, yh, zh[STORM_TRACKING_W_LEVEL], #low-level updraft height, NOT surface — see STORM_TRACKING_W_LEVEL definition
            threshold_percentile=STORM_TRACKING_W_PERCENTILE
        )

        bounds = get_search_bounds(storm_center_x, storm_center_y) # search box for this frame


        storm_metrics = { # low-level updraft centroid (keys keep their historical 'sfc' names)
            'w_sfc_x': storm_center_x,
            'w_sfc_y': storm_center_y,
        }

        # This frame's fields
        zdr_3d = zdr_all[t]

        temp_3d = temp_all[t]
        w_3d = w_all[t]


        #3D boolean for this frame's temperature constraint. The local mask is always built:
        #under 'environmental' it still feeds the added/removed diagnostic below.
        temp_mask_local = (temp_3d >= temp_min_k) & (temp_3d <= temp_max_k)
        if TEMPERATURE_CRITERION == 'local':
            temp_mask = temp_mask_local
            print(f"    Temperature filtering: LOCAL pointwise, "
                  f"{TEMP_MIN_C}°C to {TEMP_MAX_C}°C")
        else:
            temp_mask = np.broadcast_to(env_band[:, None, None],
                                        temp_3d.shape)
            print(f"    Temperature filtering: ENVIRONMENTAL, levels "
                  f"k={env_info['k_first']}..{env_info['k_last']} "
                  f"({env_info['z_first']:.3f}-{env_info['z_last']:.3f} km)")


        frame_detections = {} # {track_id: coords} for tracks detected this frame

        print("\n  [DETECTION]")
        print("    Searching for ZDR columns in storm-relative region...")

        # Search region: square box about the storm centre, below MAX_HEIGHT_KM
        x_mask = (xh >= bounds['x_min']) & (xh <= bounds['x_max'])
        y_mask = (yh >= bounds['y_min']) & (yh <= bounds['y_max'])
        z_mask = (zh <= MAX_HEIGHT_KM)

        spatial_mask_3d = np.zeros(zdr_3d.shape, dtype=bool)


        y_indices = np.where(y_mask)[0]
        x_indices = np.where(x_mask)[0]
        z_indices = np.where(z_mask)[0]


        z_ix, y_ix, x_ix = np.ix_(z_indices, y_indices, x_indices)


        spatial_mask_3d[z_ix, y_ix, x_ix] = True




        # Combine the search box with the temperature gate
        combined_mask = spatial_mask_3d & temp_mask
        #'added'/'removed' are relative to the local gate (see TEMPERATURE_CRITERION) and
        #reported separately: a net count would hide a trade that can differ between
        #simulations (e.g., with cold-pool strength).
        stats = dict(spatial_voxels=np.sum(spatial_mask_3d),
                     temp_voxels=np.sum(temp_mask),
                     combined_voxels=np.sum(combined_mask))
        stats['local_voxels'] = int(np.sum(spatial_mask_3d & temp_mask_local))
        stats['added_vs_local'] = int(np.sum(
            spatial_mask_3d & temp_mask & ~temp_mask_local))
        stats['removed_vs_local'] = int(np.sum(
            spatial_mask_3d & ~temp_mask & temp_mask_local))
        logger.log_detection_stats("SPATIAL_MASK", **stats)
        spatial_mask_3d = combined_mask


        core_regions = core_detector.find_core_regions(zdr_3d, zh, spatial_mask_3d)

        if len(core_regions) == 0:
            print("    No core regions found")

            #Nothing detected: update_tracks() with no matches ages and purges tracks, so
            #that rule lives in one place.
            update_tracks(tracks, {}, zh, xh, yh, t)

            logger.log_detection_stats("FINAL_DETECTIONS", count=0, active_tracks=len(tracks))
            #frame_detections stays empty (initialized above)

        else:
            print(f"  [GROWTH] Growing {len(core_regions)} cores...")
            raw_detections = []

            for core_mask in core_regions:

                coords = core_detector.grow_from_core(
                    core_mask, zdr_3d,
                    allowed_region_mask=spatial_mask_3d,
                    temperature_mask=temp_mask
                )

                if coords is None:
                    continue

                z_idx, y_idx, x_idx = extract_indices(coords)
                zdr_vals = zdr_3d[z_idx, y_idx, x_idx]

                raw_detections.append((coords, zdr_vals))

            print(f"    Grown {len(raw_detections)} raw detections")

            reject_reasons = { # per-frame rejection counts by validation test
                'too_small': 0, 'no_core': 0,
                'bad_height': 0, 'bad_extent': 0, 'bad_proximity': 0, 'neg_updraft': 0 # 'neg_updraft' = p75(w) below W_P75_THRESHOLD_MS
            }

            def reject_detection(category, reason, **metrics):
                """Count, log, and skip past a rejected object."""
                nonlocal temp_id  # Access temp_id from outer scope
                reject_reasons[category] += 1
                logger.log_object_decision(temp_id, "REJECT", reason, **metrics)
                temp_id += 1

            print(f"  [VALIDATION] Validating {len(raw_detections)} detections...")

            validated_detections = {}
            temp_id = 0 # per-frame object IDs, used before track IDs are assigned

            # Validation: each test either rejects the object and moves on, or passes it to the next
            for coords, zdr_vals in raw_detections:

                if len(coords) < MIN_COLUMN_VOXELS:
                    reject_detection('too_small',
                                   f"too small ({len(coords)} < {MIN_COLUMN_VOXELS} voxels)",
                                   voxels=len(coords))
                    continue

                z_idx, y_idx, x_idx = extract_indices(coords)


                has_core, core_reason = structural_analyzer.find_vertical_core(
                    coords, zdr_vals, zh, cell_dz_km
                )

                if not has_core:
                    reject_detection('no_core', core_reason, voxels=len(coords))
                    continue

                height_extent = physical_height_extent(z_idx, zh, cell_dz_km)

                if height_extent < MIN_COLUMN_HEIGHT_KM:
                    reject_detection('bad_height',
                                   f"height too short ({height_extent:.2f} < {MIN_COLUMN_HEIGHT_KM} km)",
                                   voxels=len(coords), height=f"{height_extent:.2f}")
                    continue

                x_coords_check = xh[x_idx]
                y_coords_check = yh[y_idx]
                horiz_extent_check = max( # larger of the x and y spans, cell edge to cell edge
                    np.max(x_coords_check) - np.min(x_coords_check) + dx_km,
                    np.max(y_coords_check) - np.min(y_coords_check) + dy_km
                )

                if horiz_extent_check > MAX_HORIZONTAL_EXTENT_KM:
                    reject_detection('bad_extent',
                                   f"too wide ({horiz_extent_check:.2f} > {MAX_HORIZONTAL_EXTENT_KM} km)",
                                   voxels=len(coords), h_extent=f"{horiz_extent_check:.2f}")
                    continue


                prox_ok, distance = structural_analyzer.check_storm_proximity(
                    coords, zh, xh, yh, storm_metrics
                )

                if not prox_ok:
                    reject_detection('bad_proximity',
                                   f"too far from storm ({distance:.2f} km)",
                                   voxels=len(coords), distance=f"{distance:.2f}")
                    continue

                # p75(w) check (rationale at W_P75_THRESHOLD_MS)
                w_vals   = w_3d[z_idx, y_idx, x_idx]
                p75_w    = float(np.nanpercentile(w_vals, 75))
                #not (x >= t), not x < t, so an all-NaN p75 is rejected rather than accepted
                if not (p75_w >= W_P75_THRESHOLD_MS):
                    reject_detection('neg_updraft',
                                   f"p75 w below threshold ({p75_w:.3f} < {W_P75_THRESHOLD_MS} m/s)",
                                   voxels=len(coords),
                                   p75_w=f"{p75_w:.3f}")
                    continue


                validated_detections[temp_id] = (coords, zdr_vals) # passed every test
                logger.log_object_decision(temp_id, "ACCEPT", "passed all checks",
                                          voxels=len(coords),
                                          zdr_max=f"{np.nanmax(zdr_vals):.2f}",
                                          p75_w=f"{p75_w:.3f}")
                temp_id += 1

            print(f"    {len(validated_detections)} detections passed validation")


            if sum(reject_reasons.values()) > 0:
                print(f"    Rejection summary: {dict(reject_reasons)}")

            if len(validated_detections) == 0:
                print("    ⚠️  No detections passed validation")

                update_tracks(tracks, {}, zh, xh, yh, t) #same ageing/purging path as above

                logger.log_detection_stats("FINAL_DETECTIONS", count=0, active_tracks=len(tracks))
                #frame_detections stays empty (initialized above)

            else:
                # Merge fragments of the same column, then match to existing tracks
                print(f"\n  [MERGING] Checking for vertically-structured fragments...")
                detections_before_merge = len(validated_detections)
                validated_detections = apply_vertical_fragment_merger(validated_detections, zh, xh, yh)

                if len(validated_detections) != detections_before_merge:
                    print(f"    Vertical merge: {detections_before_merge} → {len(validated_detections)} detections")
                else:
                    print(f"    No merging needed")


                print(f"\n  [TRACKING] Matching to existing tracks...")
                print(f"    Active tracks: {len(tracks)}")
                print(f"    New detections: {len(validated_detections)}")

                matched, unmatched = match_detections_to_tracks(
                    tracks, validated_detections, zh, xh, yh,
                    max_distance_km=VOLUME_CENTROID_MAX_JUMP_KM
                )

                print(f"    Matched: {len(matched)} detections to existing tracks")
                print(f"    Unmatched: {len(unmatched)} new detections")


                n_updated, n_dead = update_tracks(
                    tracks, matched, zh, xh, yh, t
                )

                print(f"    Updated {n_updated} tracks, removed {n_dead} dead tracks")


                new_tracks_created, next_track_id = create_new_tracks(
                    unmatched, zh, xh, yh, t, next_track_id
                )

                tracks.update(new_tracks_created)

                if len(new_tracks_created) > 0:
                    print(f"    Created {len(new_tracks_created)} new tracks (IDs: {list(new_tracks_created.keys())})")


                for track_id, track in tracks.items(): # tracks detected this frame
                    if track.last_seen_frame == t:
                        frame_detections[track_id] = track.current_coords

        # No voxel may belong to two tracks after merging. If one does, the merge logic
        # failed: raise rather than let a later track overwrite it in the mask.
        all_coords = list(frame_detections.values())
        if all_coords:
            total_voxels = sum(len(c) for c in all_coords)
            n_unique = len(np.unique(np.vstack(all_coords), axis=0))
            if n_unique < total_voxels:
                raise RuntimeError(
                    f"Frame {t}: {total_voxels - n_unique} voxel(s) claimed by "
                    f"more than one track after merging -- merge logic failed "
                    f"to unify overlap."
                )

        # Stamp track IDs into the 3D mask for this frame
        for track_id, coords in frame_detections.items():
            z_idx, y_idx, x_idx = extract_indices(coords)
            track_mask_all[t, z_idx, y_idx, x_idx] = track_id

        print(f"  Tracks present this frame: {sorted(frame_detections)}")

        for track_id, coords in frame_detections.items(): #one CSV row per track present this frame
            detection_records.append({
                'frame': t,
                'file_index': matched_indices[t],
                'track_id': track_id,
                'voxels': len(coords), #coords are unique (argwhere / merge dedup; checked above)
            })

        # free memory between frames
        gc.collect()


    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)


    #Explicit columns so a run with no detections still writes a header (downstream code
    #groups by track_id). Must match the record keys exactly: a missing name is silently
    #dropped, an extra one becomes an all-NaN column.
    _DETECTION_COLUMNS = ['frame', 'file_index', 'track_id', 'voxels']
    detections_df = pd.DataFrame(detection_records, columns=_DETECTION_COLUMNS)
    detections_csv = os.path.join(output_dir, f'detections_{RUN_ID}.csv')
    #Stamp the criterion so the CSV identifies itself wherever it ends up
    detections_df['temperature_criterion'] = TEMPERATURE_CRITERION
    detections_df.to_csv(detections_csv, index=False)
    print(f"Detections: {detections_csv}")


    # Track-ID mask (0 = background); mask.isel(time=t) is a 3D array that can index any CM1 variable
    mask_ds = xr.Dataset(
        {'track_id': (['time', 'zh', 'yh', 'xh'], track_mask_all)},
        coords={
            'time': np.array(matched_indices, dtype=np.int32),
            'zh': zh, 'yh': yh, 'xh': xh
        }
    )
    mask_ds['track_id'].attrs['description'] = 'ZDR column track ID per voxel (0 = background)'
    mask_ds['track_id'].attrs['units'] = 'dimensionless'

    # Provenance: every scalar module-level parameter, collected programmatically so the
    # mask file describes itself and cannot drift from the code.
    mask_ds.attrs['run_id'] = str(RUN_ID)
    mask_ds.attrs['source_script'] = os.path.basename(__file__)
    mask_ds.attrs['created'] = pd.Timestamp.now().isoformat()
    mask_ds.attrs['method'] = 'seeded region growing from ZDR cores, with fragment merging, temperature gating, and centroid tracking'
    _g = globals()
    for _name in sorted(n for n in _g if n.isupper() and isinstance(_g[n], (int, float, str))):
        _val = _g[_name]
        mask_ds.attrs[_name] = int(_val) if isinstance(_val, bool) else _val #NetCDF has no boolean attribute type

    mask_ds.attrs['GRID_SPACING_DX_KM'] = float(dx_km) #grid diagnostics are computed per-run, not module-level
    mask_ds.attrs['GRID_SPACING_DY_KM'] = float(dy_km)
    mask_ds.attrs['GRID_SPACING_DZ_MIN_KM'] = float(dz_spacing_km.min())
    mask_ds.attrs['GRID_SPACING_DZ_MAX_KM'] = float(dz_spacing_km.max())
    mask_ds.attrs['GRID_SPACING_DZ_MEAN_KM'] = float(dz_spacing_km.mean())
    mask_ds.attrs['TEMPERATURE_FILTERING'] = 'enabled_at_search_stage'
    #TEMPERATURE_CRITERION and ENV_LEVEL_RULE were stamped by the loop above; the
    #diagnosed levels are per-run, so record them explicitly.
    if TEMPERATURE_CRITERION == 'environmental':
        mask_ds.attrs['ENV_FREEZE_LEVEL_KM'] = float(env_info['z_freeze_km'])
        mask_ds.attrs['ENV_MINUS40_LEVEL_KM'] = float(env_info['z_minus40_km'])
        mask_ds.attrs['ENV_LEVEL_K_FIRST'] = int(env_info['k_first'])
        mask_ds.attrs['ENV_LEVEL_K_LAST'] = int(env_info['k_last'])
        mask_ds.attrs['ENV_LEVEL_Z_FIRST_KM'] = float(env_info['z_first'])
        mask_ds.attrs['ENV_LEVEL_Z_LAST_KM'] = float(env_info['z_last'])
    mask_ds['track_id'].encoding = {'dtype': 'int16', 'zlib': True, 'complevel': 4}
    mask_path = os.path.join(output_dir, f'column_masks_{RUN_ID}.nc')
    mask_ds.to_netcdf(mask_path)
    mask_ds.close()
    print(f"Column masks: {mask_path}")
    del track_mask_all  # Free memory


    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Total detections: {len(detections_df)}")
    print(f"Tracks still active at final frame: {len(tracks)}")

    print(f"\nTemperature Filtering Details:")
    print(f"  Criterion: {TEMPERATURE_CRITERION}")
    print(f"  Temperature range: {TEMP_MIN_C}°C to {TEMP_MAX_C}°C")

    print(f"\nOutput directory: {output_dir}")

    # Explicit cleanup to free memory
    print("\nCleaning up resources...")
    cm1.close()
    print("✓ Resources freed successfully")

if __name__ == '__main__':
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='ZDR column detection and tracking for one CM1 simulation')
    parser.add_argument('--cm1-dir', type=str, required=True,
                       help='Path to the CM1 output directory; CR-SIM output is read from <cm1-dir>/crsim/out/')
    parser.add_argument('--run-id', type=str, required=True,
                       help='Run identifier for output naming (e.g., 2m_torV2_n00)')
    parser.add_argument('--min-time', type=int, default=45,
                       help='First file index to process (default: 45)')
    parser.add_argument('--max-time', type=int, default=120,
                       help='Last file index to process (default: 120)')

    args = parser.parse_args()

    # Set global variables
    CM1OUT_DIR = args.cm1_dir.rstrip('/') + '/'
    CRSIM_SUBDIR = os.path.join(CM1OUT_DIR, 'crsim', 'out')
    RUN_ID = args.run_id
    MIN_CRSIM_IDX = args.min_time
    MAX_CRSIM_IDX = args.max_time

    print(f"\n{'='*80}")
    print(f"ZDR BATCH PROCESSING")
    print(f"{'='*80}")
    print(f"CM1 Directory: {CM1OUT_DIR}")
    print(f"CRSIM Directory: {CRSIM_SUBDIR}")
    print(f"Run ID: {RUN_ID}")
    print(f"Time Range: {MIN_CRSIM_IDX} to {MAX_CRSIM_IDX}")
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

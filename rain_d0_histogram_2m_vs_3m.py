"""
Ensemble rain median volume diameter (D0) histogram: NSSL 2-moment vs 3-moment
microphysics, tornadic vs non-tornadic CM1 supercell ensembles.

Produces one figure and one CSV:
    ensemble_rain_d0_1d_timenorm.png
    ensemble_rain_d0_1d_timenorm.csv

Quantity plotted
----------------
For every grid point with rain (qr > EPS_Q and Nt > EPS_N; 3M also Z > EPS_Z), D0
is computed from the model's gamma drop size distribution. D0 values are binned
(0-15 mm, 0.05 mm bins) over the full 3-D domain for each output time in the
file window.

For each ensemble member, the per-time histograms are summed and divided by the
number of output times processed for that member (time normalization). The four
curves are the equal-weight average of these per-member histograms over the
members in each category (2M/3M x tornadic/non-tornadic).

Units: mean number of grid points per bin, per output time, per member.

Shape parameter (alpha)
-----------------------
2M: alpha = 0 (fixed, matching the model configuration).
3M: alpha diagnosed from the predicted 0th, 3rd and 6th moments via solve_alpha,
    then cast to float64 before D0 (see rain_d0_histogram).

Failure policy
--------------
Errors are not caught. A missing variable, unreadable file, or a cached partial
that does not match the current configuration stops the run.
"""

import gc
import os
from datetime import datetime

import matplotlib.pyplot as plt
import metpy.calc as mpcalc
import numpy as np
import pandas as pd
import xarray as xr
from metpy.units import units
from scipy.special import gamma as gamma_

# ==============================================================================
# CONFIGURATION
# ==============================================================================

BASE_PATH = '/scratch/negishi/msiers'
MEMBER_DIR_TEMPLATE = 'coffer_cm1_nssl{scheme}_{storm_type}V2_{member}'
OUTPUT_DIR = 'rain_d0_histogram_output'

SCHEMES = ['2m', '3m']
STORM_TYPES = ['tor', 'nt']
MEMBERS = [f'n{i:02d}' for i in range(0, 15)]

# Output-file window, selected by file NUMBER (inclusive), not list position.
FILE_START = 45
N_FILES = 120
FILE_TEMPLATE = 'cm1out_{:06d}.nc'

# D0 bin edges (mm)
D0_BINS_MM = np.arange(0, 15.05, 0.05)
D0_CENTERS_MM = (D0_BINS_MM[:-1] + D0_BINS_MM[1:]) / 2

EPS_Q = 1.e-14   # kg/kg
EPS_N = 1.e-3    # m^-3
EPS_Z = 1.e-32   # m^6 m^-3

# CM1 variables read from each output file (nothing else is loaded)
REQUIRED_VARS = {
    '2m': ['prs', 'th', 'qv', 'qr', 'crw'],
    '3m': ['prs', 'th', 'qv', 'qr', 'crw', 'zrw'],
}

# Written into every cached partial and checked on reuse.
PARTIAL_FORMAT = 'rain_d0_timenorm_v1'

# ==============================================================================
# DSD FUNCTIONS
# Adapted from Dan Dawson's DSDlib.py. Formulas are unchanged. One deliberate
# modification: invalid voxels are returned as NaN rather than sentinel values,
# so they drop out of the histograms instead of being binned.
# ==============================================================================

def solve_alpha(rhoa, cx, q, Ntx, Z):
    """Diagnose gamma shape parameter alpha from the q-N-Z relationship (3M only)."""
    epsQ = EPS_Q
    epsN = EPS_N
    epsZ = EPS_Z
    alphaMax = 40.0

    tmp1 = cx / (rhoa * q)
    g = tmp1 * Z * tmp1 * Ntx

    valid_mask = (q > epsQ) & (Ntx > epsN) & (Z > epsZ)
    g = np.where(valid_mask, g, -99.0)

    a = np.full_like(q, np.nan)

    g2 = g * g
    a = np.where((g >= 20.0) & valid_mask, 0.0, a)
    a = np.where((g < 20.0) & (g >= 13.31) & valid_mask, 3.3638e-3*g2 - 1.7152e-1*g + 2.0857e+0, a)
    a = np.where((g < 13.31) & (g >= 7.123) & valid_mask, 1.5900e-2*g2 - 4.8202e-1*g + 4.0108e+0, a)
    a = np.where((g < 7.123) & (g >= 4.200) & valid_mask, 1.0730e-1*g2 - 1.7481e+0*g + 8.4246e+0, a)
    a = np.where((g < 4.200) & (g >= 2.946) & valid_mask, 5.9070e-1*g2 - 5.7918e+0*g + 1.6919e+1, a)
    a = np.where((g < 2.946) & (g >= 1.793) & valid_mask, 4.3966e+0*g2 - 2.6659e+1*g + 4.5477e+1, a)
    a = np.where((g < 1.793) & (g >= 1.405) & valid_mask, 4.7552e+1*g2 - 1.7958e+2*g + 1.8126e+2, a)
    a = np.where((g < 1.405) & (g >= 1.230) & valid_mask, 3.0889e+2*g2 - 9.0854e+2*g + 6.8995e+2, a)
    a = np.where((g < 1.230) & valid_mask, alphaMax, a)

    return np.maximum(0., np.minimum(a, alphaMax))


def cal_lamda(rhoa, q, Ntx, cx, alpha):
    """Gamma DSD slope parameter lambda (m^-1)."""
    gamma1 = gamma_(1.0 + alpha)
    gamma4 = gamma_(4.0 + alpha)
    lamda = ((gamma4 / gamma1) * cx * Ntx / (rhoa * q))**(1.0 / 3.0)
    lamda = np.where(rhoa * q > 0.0, lamda, 0.0)
    return lamda


def cal_D0(rhoa, q, Ntx, cx, alpha):
    """Median volume diameter D0 (m), D0 = (3.672 + alpha) / lambda."""
    lamda = cal_lamda(rhoa, q, Ntx, cx, alpha)
    D0 = (3.672 + alpha) / lamda
    D0 = np.where(lamda > 0.0, D0, np.nan)
    return D0

# ==============================================================================
# PER-FILE AND PER-MEMBER PROCESSING
# ==============================================================================

def rain_d0_histogram(filepath, scheme):
    """Return rain D0 bin counts (length len(D0_BINS_MM) - 1) for one CM1 output file."""
    needed = REQUIRED_VARS[scheme]
    with xr.open_dataset(filepath) as ds:
        cm1 = ds[needed].load()
    if 'time' in cm1.dims:
        cm1 = cm1.isel(time=0)

    temperature = mpcalc.temperature_from_potential_temperature(
        cm1['prs'] * units.Pa,
        cm1['th'] * units.K
    )
    air_density = mpcalc.density(
        cm1['prs'] * units.Pa,
        temperature,
        mixing_ratio=cm1['qv'] * units('kg/kg')
    )

    pw = 1000                    # liquid water density (kg m^-3)
    cx = (np.pi / 6) * pw        # mass-diameter coefficient, m = cx * D^3
    Nt = cm1['crw'] * air_density                     # total number concentration (m^-3)
    rain_mask = (cm1['qr'].values > EPS_Q) & (Nt.values > EPS_N)

    if scheme == '2m':
        alpha = np.zeros_like(cm1['qr'].values)
    else:  # '3m' (any other scheme already raised KeyError at REQUIRED_VARS)
        Z_rain = cm1['zrw'] * air_density
        alpha = solve_alpha(rhoa=air_density.values, cx=cx, q=cm1['qr'].values,
                            Ntx=Nt.values, Z=Z_rain.values)
        # CM1 fields are float32, so alpha is too. Cast before cal_D0: in float32,
        # gamma_(4 + alpha) overflows to inf for alpha > ~31 (D0 -> 0) and
        # gamma_(1 + alpha) for alpha > ~34 (D0 -> NaN).
        alpha = alpha.astype(np.float64)

    D0 = cal_D0(rhoa=air_density.values, q=cm1['qr'].values, Ntx=Nt.values, cx=cx, alpha=alpha)
    D0 = np.where(rain_mask, D0, np.nan)

    d0_mm = (D0 * 1000).flatten()
    counts, _ = np.histogram(d0_mm[~np.isnan(d0_mm)], bins=D0_BINS_MM)

    cm1.close()
    return counts


def member_files(scheme, storm_type, member):
    """Existing output files for one member within [FILE_START, N_FILES], by number."""
    member_dir = os.path.join(BASE_PATH, MEMBER_DIR_TEMPLATE.format(
        scheme=scheme, storm_type=storm_type, member=member))
    candidates = [os.path.join(member_dir, FILE_TEMPLATE.format(t))
                  for t in range(FILE_START, N_FILES + 1)]
    return [f for f in candidates if os.path.isfile(f)]


def partial_path(scheme, storm_type, member):
    return os.path.join(OUTPUT_DIR, f'partial_{scheme}_{storm_type}_{member}.nc')


def process_member(scheme, storm_type, member):
    """Sum per-file D0 counts for one member and cache them to a partial file."""
    files = member_files(scheme, storm_type, member)
    if not files:
        raise FileNotFoundError(
            f"No files in window {FILE_START}-{N_FILES} for {scheme} {storm_type} {member}")

    hist_sum = np.zeros(len(D0_BINS_MM) - 1)
    for i, filepath in enumerate(files):
        hist_sum += rain_d0_histogram(filepath, scheme)
        # Required, not cosmetic: the per-file arrays sit in reference cycles
        # that Python's automatic collector frees too rarely for arrays this
        # large; without this, memory grows file to file until the job is killed.
        gc.collect()
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{len(files)} files")

    ds = xr.Dataset(
        data_vars={'hist_d0': (['d0_bin'], hist_sum)},
        coords={'d0_bin': D0_CENTERS_MM,
                'd0_bin_edge': D0_BINS_MM},
        attrs={'partial_format': PARTIAL_FORMAT,
               'scheme': scheme, 'storm_type': storm_type, 'member': member,
               'file_start': FILE_START, 'file_end': N_FILES,
               'files_expected': N_FILES - FILE_START + 1,
               'files_processed': len(files)}
    )
    # Write to a temporary name first so an interrupted write never leaves a
    # partial that looks complete.
    final_path = partial_path(scheme, storm_type, member)
    tmp_path = final_path + '.tmp'
    ds.to_netcdf(tmp_path)
    os.replace(tmp_path, final_path)


def load_partial(scheme, storm_type, member):
    """Load a cached partial, raising if it was made under a different configuration."""
    path = partial_path(scheme, storm_type, member)
    with xr.open_dataset(path) as ds:
        a = ds.attrs
        expected = {'partial_format': PARTIAL_FORMAT, 'scheme': scheme,
                    'storm_type': storm_type, 'member': member,
                    'file_start': FILE_START, 'file_end': N_FILES}
        for key, val in expected.items():
            if key not in a or a[key] != val:
                raise ValueError(f"{path}: attribute '{key}' is {a.get(key)!r}, "
                                 f"expected {val!r}. Delete the partial and rerun.")
        if not np.array_equal(ds['d0_bin_edge'].values, D0_BINS_MM):
            raise ValueError(f"{path}: bin edges differ from D0_BINS_MM. "
                             f"Delete the partial and rerun.")
        hist = ds['hist_d0'].values.astype(float)
        n_files = int(a['files_processed'])
        n_expected = int(a['files_expected'])
    if n_files < 1:
        raise ValueError(f"{path}: files_processed = {n_files}")
    return hist, n_files, n_expected

# ==============================================================================
# OUTPUT
# ==============================================================================

STYLES = {
    '2m_tor': ('b-', '2M Tornadic'),
    '2m_nt': ('b--', '2M Non-tornadic'),
    '3m_tor': ('r-', '3M Tornadic'),
    '3m_nt': ('r--', '3M Non-tornadic'),
}


def plot_d0(curves, filename):
    plt.figure(figsize=(12, 8))
    for key, (style, label) in STYLES.items():
        plt.plot(D0_CENTERS_MM, curves[key], style, linewidth=2, label=label)
    plt.xlabel('D0 (mm)', fontsize=12)
    plt.ylabel('Mean Grid Point Count per Time Step per Member (log₁₀)', fontsize=12)
    plt.yscale('log')
    plt.title('Ensemble Rain D0 Mean (Time-Normalized)', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, which='both', alpha=0.3)
    plt.xlim(0, 10)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def save_csv(curves, filename):
    df = pd.DataFrame({
        'D0_bin_center_mm': D0_CENTERS_MM,
        'D0_bin_left_edge_mm': D0_BINS_MM[:-1],
        'D0_bin_right_edge_mm': D0_BINS_MM[1:],
        'mean_count_per_timestep_2m_tornadic': curves['2m_tor'],
        'mean_count_per_timestep_2m_nontornadic': curves['2m_nt'],
        'mean_count_per_timestep_3m_tornadic': curves['3m_tor'],
        'mean_count_per_timestep_3m_nontornadic': curves['3m_nt'],
    })
    df.to_csv(filename, index=False)
    print(f"Saved: {filename}")

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("=" * 80)
    print("ENSEMBLE RAIN D0 HISTOGRAM (TIME-NORMALIZED)")
    print(f"Started: {datetime.now()}")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Per-member processing (cached) ---------------------------------------
    for scheme in SCHEMES:
        for storm_type in STORM_TYPES:
            for member in MEMBERS:
                if os.path.exists(partial_path(scheme, storm_type, member)):
                    print(f"Cached: {scheme.upper()} {storm_type.upper()} {member.upper()}")
                    continue
                print(f"\nProcessing {scheme.upper()} {storm_type.upper()} {member.upper()}...")
                process_member(scheme, storm_type, member)

    # --- Combine: time-normalize each member, then average members -------------
    curves = {}
    gaps = []
    for scheme in SCHEMES:
        for storm_type in STORM_TYPES:
            cat = f'{scheme}_{storm_type}'
            total = None
            for member in MEMBERS:
                hist, n_files, n_expected = load_partial(scheme, storm_type, member)
                if n_files != n_expected:
                    gaps.append(f'{cat}_{member}: {n_files}/{n_expected} files on disk')
                time_normed = hist / n_files
                total = time_normed if total is None else total + time_normed
            curves[cat] = total / len(MEMBERS)

    print("\n" + "=" * 80)
    print("COMPLETENESS")
    print("=" * 80)
    n_members = len(SCHEMES) * len(STORM_TYPES) * len(MEMBERS)
    if gaps:
        print(f"⚠ {len(gaps)} member(s) have missing output times in the window "
              f"(each is normalized by its own file count):")
        for g in gaps:
            print(f"   - {g}")
    else:
        print(f"✔ All {n_members} members complete "
              f"({N_FILES - FILE_START + 1} output times each)")

    # --- Output ----------------------------------------------------------------
    save_csv(curves, os.path.join(OUTPUT_DIR, 'ensemble_rain_d0_1d_timenorm.csv'))
    plot_d0(curves, os.path.join(OUTPUT_DIR, 'ensemble_rain_d0_1d_timenorm.png'))

    print(f"\nFinished: {datetime.now()}")


if __name__ == '__main__':
    main()

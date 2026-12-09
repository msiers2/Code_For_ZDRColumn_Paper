#!/usr/bin/env python3
"""
Rainy-Point Mean Evaporation & Cooling Rate by Level: 2M vs 3M Microphysics
============================================================================

Bulk rain evaporation rate (QREVP) and latent cooling rate
(COOL_RATE = (Lv / cp) * QREVP) at ~0.1–1.0 km AGL for every member of the
NSSL 2-moment (2M) and 3-moment (3M) CM1 ensembles.

Rates are diagnosed offline from each member's model state with a gamma DSD
(2M: alpha = 0; 3M: alpha from the q–N–Z moment ratio, Milbrandt & Yau 2005)
and a ventilation-corrected diffusional growth equation (constants from
Ferrier 1994). They are not the model's internal evaporation tendencies.

Each plotted value is one member's mean over rainy points (qr > EPS_Q,
N > EPS_N) at the model level nearest each target height, time-averaged over
FILE_START–FILE_END; timesteps with no rain are skipped. Supersaturated rainy
points (S > 0, condensation) are included in the means. Rates are per minute
(kg/kg/min, K/min); negative = evaporation/cooling (subsaturated air).

Outputs (OUTPUT_DIR):
  violinplot_mean_by_scheme_by_level.png  QREVP (top), COOL_RATE (bottom);
                                          median bar; one marker per member
                                          (circle = tornadic, triangle =
                                          non-tornadic)
  violin_plot_values.csv                  the plotted values

References
----------
Ferrier, B. S., 1994: A double-moment multiple-phase four-class bulk ice
    scheme. Part I. J. Atmos. Sci., 51, 249–280.
Milbrandt, J. A., and M. K. Yau, 2005: A multimoment bulk microphysics
    parameterization. Parts I–II. J. Atmos. Sci., 62, 3051–3081.

Evaporation code adapted by Dan Dawson from Jason Milbrandt's microphysics code.

Author: Morgan Siers
"""

# ══ IMPORTS ═══════════════════════════════════════════════════════════════════

import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from scipy.special import gamma as gamma_

import metpy.calc as mpcalc
from metpy.units import units

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

warnings.filterwarnings('ignore')


# ══ CONFIGURATION ═════════════════════════════════════════════════════════════

# CM1 run folders: coffer_cm1_nssl{scheme}_{event}_{member}/cm1out_XXXXXX.nc
BASE_DIR = '/scratch/negishi/msiers'
OUTPUT_DIR = 'evaporation_violins_by_level123'

# Target heights (km AGL); each is matched to the nearest model level
TARGET_HEIGHTS_KM = [0.10, 0.50, 1.00]

# CM1 output files to include (inclusive)
FILE_START = 45
FILE_END = 120

# Colors for 2M vs 3M; member markers by event
COLORS = {'2m': '#2E86AB', '3m': '#E63946'}
EVENT_MARKERS = {'torV2': 'o', 'ntV2': '^'}
EVENT_LABELS = {'torV2': 'Tornadic', 'ntV2': 'Non-tornadic'}

output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(exist_ok=True, parents=True)


# ══ PHYSICAL CONSTANTS (SI units) ═════════════════════════════════════════════

PW = 1000.0              # Water density (kg/m³)
CX = (np.pi / 6.0) * PW  # Mass–diameter constant, m = CX * D³ (kg/m³)

Lv = 2.501e6             # Latent heat of vaporization (J/kg)
Rv = 461.5               # Gas constant for water vapor (J/kg/K)
cp = 1005.0              # Specific heat of dry air at constant pressure (J/kg/K)

# Minimum thresholds for rain
EPS_Q = 1.e-14           # Mixing ratio (kg/kg)
EPS_N = 1.e-3            # Number concentration (#/m³)
EPS_Z = 1.e-32           # Reflectivity (m⁶/m³)


# ══ DROP-SIZE DISTRIBUTION FUNCTIONS ══════════════════════════════════════════

def solve_alpha(rhoa, cx, q, Ntx, Z):
    """
    Gamma shape parameter alpha (3M only) from the q–N–Z moment ratio, using
    the Milbrandt & Yau (2005) piecewise-polynomial fit. Units: rhoa, cx in
    kg/m³; q in kg/kg; Ntx in #/m³; Z in m⁶/m³. Returns alpha in [0, 40];
    NaN where q, N, or Z is below threshold.
    """
    alphaMax = 40.0
    tmp1 = cx / (rhoa * q)
    g = tmp1 * Z * tmp1 * Ntx

    valid_mask = (q > EPS_Q) & (Ntx > EPS_N) & (Z > EPS_Z)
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
    """Slope parameter lambda (m⁻¹) of the gamma DSD, from rain mass and number."""
    gamma1 = gamma_(1.0 + alpha)
    gamma4 = gamma_(4.0 + alpha)
    lamda = ((gamma4 / gamma1) * cx * Ntx / (rhoa * q))**(1.0 / 3.0)
    return np.where(rhoa * q > 0.0, lamda, 0.0)


def cal_N0(rhoa, q, Ntx, cx, alpha):
    """
    Intercept parameter N0 (m^-(4+alpha)) of the gamma DSD.
    lambda^(1+alpha) is applied in two halves to avoid overflow.
    """
    gamma1 = gamma_(1.0 + alpha)
    lamda = cal_lamda(rhoa, q, Ntx, cx, alpha)
    lamda = lamda.astype(np.float64)
    try:
        alpha = alpha.astype(np.float64)
    except:
        pass

    N0 = Ntx * lamda**(0.50 * (1.0 + alpha)) * \
        (1.0 / gamma1) * lamda**(0.50 * (1.0 + alpha))

    N0 = np.where(lamda >= 0.0, N0, 0.0)
    return N0


# ══ EVAPORATION CALCULATION ═══════════════════════════════════════════════════

def calc_evap(rho, T, p, qv, N0, lamda, mu):
    """
    Bulk rain evaporation and latent cooling rates for a gamma DSD, adapted
    from Jason Milbrandt's microphysics code (via Dan Dawson). Inputs in SI
    (N0 in m^-(4+alpha)); mu is the shape parameter alpha. Returns QREVP
    (kg/kg/s) and COOL_RATE (K/s), both negative when subsaturated.
    """

    # Air-density correction to fallspeed
    rho_ref = 1.225
    gamma_factor = np.sqrt(rho_ref / rho)

    # Ventilation coefficients and rain fallspeed constants (Ferrier 1994)
    Avx = 0.78
    Bvx = 0.30
    afr = 4854.0
    bfr = 1.0
    ffr = 195.0

    # Diffusivity of water vapor in air (m²/s)
    Cdiff = (2.2157e-5 + 0.0155e-5 * (T - 273.15)) * 1e5 / p

    # Dynamic viscosity (Sutherland's law) and kinematic viscosity
    MUdyn = 1.72e-5 * (393. / (T + 120.)) * (T / 273.16)**1.5
    MUkin = MUdyn / rho

    # Schmidt number to the one-third power
    ScTHRD = (MUkin / Cdiff)**(1. / 3.)

    # Bulk ventilation coefficient for rain (gamma functions, exponents, VENTr)
    GR16 = gamma_(2. + mu)
    GR17 = gamma_(2.5 + mu + 0.5 * bfr)
    cexr5 = 2. + mu
    cexr6 = 2.5 + mu + 0.5 * bfr
    VENTr = Avx * GR16 / (lamda**cexr5) + Bvx * ScTHRD * \
        np.sqrt(gamma_factor * afr / MUkin) * GR17 / (lamda + ffr)**cexr6

    # Thermal conductivity of air (W/m/K)
    Ka = 2.3971e-2 + 0.0078e-2 * (T - 273.15)

    # Saturation mixing ratio over liquid water
    QSS = mpcalc.saturation_mixing_ratio(p * units.Pa, T * units.K).magnitude

    # Thermodynamic (heat + vapor diffusion) resistance term
    ABw = (Lv**2.) / (Ka * Rv * T**2.) + 1. / (rho * QSS * Cdiff)

    # Saturation ratio minus one (negative = subsaturated)
    S = qv / QSS - 1.0

    # Evaporation rate per unit volume, kg/(m³ s)
    QREVP = 2. * np.pi * S * N0 * VENTr / ABw

    # Latent cooling rate per unit volume, K·kg/(m³ s)
    COOL_RATE = (Lv / cp) * QREVP

    # Convert to per unit mass of air: kg/kg/s and K/s
    QREVP = QREVP / rho
    COOL_RATE = COOL_RATE / rho

    return QREVP, COOL_RATE


# ══ HELPER FUNCTIONS ══════════════════════════════════════════════════════════

def find_nearest_height_index(heights_km, target_km):
    """Return (index, height) of the model level closest to target_km."""
    idx = int(np.argmin(np.abs(heights_km - target_km)))
    return idx, heights_km[idx]


def discover_runs(base_dir):
    """
    Find all 2M/3M, torV2/ntV2, n00–n14 runs that contain every required
    output file (FILE_START through FILE_END).
    """
    base_path = Path(base_dir)
    runs = []

    for scheme in ['2m', '3m']:
        for event in ['torV2', 'ntV2']:
            for member_num in range(0, 15):
                member = f'n{member_num:02d}'
                run_id = f'{scheme}_{event}_{member}'
                cm1_dir = base_path / f'coffer_cm1_nssl{scheme}_{event}_{member}'

                if not cm1_dir.exists():
                    continue

                required_files = [cm1_dir / f'cm1out_{idx:06d}.nc'
                                  for idx in range(FILE_START, FILE_END + 1)]
                missing_required = [f.name for f in required_files if not f.exists()]
                if missing_required:
                    print(f'  Skipping {run_id}: missing {len(missing_required)} required file(s) '
                          f'(e.g. {missing_required[0]}{"..." if len(missing_required) > 1 else ""})')
                    continue

                runs.append({
                    'scheme': scheme,
                    'event': event,
                    'member': member,
                    'run_id': run_id,
                    'cm1_dir': str(cm1_dir)
                })

    runs.sort(key=lambda x: (x['scheme'], x['event'], x['member']))
    print(f'\nDiscovered {len(runs)} runs')
    return runs


# ══ DATA PROCESSING ═══════════════════════════════════════════════════════════

def process_member(run_info):
    """
    Rainy-point mean QREVP and COOL_RATE for every file of one member, at each
    target level. Returns one timeseries per level, keyed by the matched
    model-level height (km).
    """
    run_id = run_info['run_id']
    scheme = run_info['scheme']
    cm1_dir = run_info['cm1_dir']

    print(f'  Processing {run_id}...')

    files_to_process = [os.path.join(cm1_dir, f'cm1out_{idx:06d}.nc')
                        for idx in range(FILE_START, FILE_END + 1)]

    # Match target heights to model levels once (shared vertical grid)
    test_ds = xr.open_dataset(files_to_process[0])
    heights = test_ds['zh'].values
    if heights.max() > 100:
        heights = heights / 1000.0
    level_indices = []
    level_heights = []
    for target_km in TARGET_HEIGHTS_KM:
        idx, actual_height = find_nearest_height_index(heights, target_km)
        level_indices.append(idx)
        level_heights.append(actual_height)
    test_ds.close()
    print('    Levels (target → model): ' + ', '.join(
        f'{t:.2f} → {h:.2f} km' for t, h in zip(TARGET_HEIGHTS_KM, level_heights)))

    # Each target height must map to its own model level; otherwise two
    # targets would share one set of timeseries lists.
    assert len(set(level_indices)) == len(level_indices), (
        f'Target heights {TARGET_HEIGHTS_KM} map to duplicate model levels '
        f'{level_heights}; adjust TARGET_HEIGHTS_KM for this vertical grid.'
    )

    results = {
        'run_id': run_id,
        'scheme': scheme,
        'event': run_info['event'],
        'member': run_info['member'],
        'per_level': {
            h: {'QREVP_mean': [], 'COOL_RATE_mean': []}
            for h in level_heights
        },
    }

    # QC: rainy points with S > 0 (condensation, not evaporation) are kept in
    # the means; counts are printed per member, with files containing rain.
    supersat_counts = {h: {'n_supersat': 0, 'n_rainy': 0} for h in level_heights}
    files_with_rain = {h: 0 for h in level_heights}

    def append_missing(lvl):
        lvl['QREVP_mean'].append(np.nan)
        lvl['COOL_RATE_mean'].append(np.nan)

    for i, filepath in enumerate(files_to_process):
        file_idx = FILE_START + i

        # Read all target levels from this file in one pass
        try:
            cm1 = xr.open_dataset(filepath)

            # CM1 writes float32; cast to float64 so the large powers in
            # calc_evap do not overflow for narrow (large-alpha) 3M DSDs.
            prs_lv = cm1['prs'].values[0, level_indices, :, :].astype(np.float64)   # (n_levels, ny, nx)
            th_lv  = cm1['th'].values[0, level_indices, :, :].astype(np.float64)
            qv_lv  = cm1['qv'].values[0, level_indices, :, :].astype(np.float64)
            qr_lv  = cm1['qr'].values[0, level_indices, :, :].astype(np.float64)
            crw_lv = cm1['crw'].values[0, level_indices, :, :].astype(np.float64)
            if scheme == '3m':
                zrw_lv = cm1['zrw'].values[0, level_indices, :, :].astype(np.float64)

        except Exception as e:
            print(f'    ERROR opening/reading file {file_idx}: {e}')
            for height_km in level_heights:
                append_missing(results['per_level'][height_km])
            continue

        # Each level gets exactly one append per file, success or failure
        for lv, height_km in enumerate(level_heights):
            lvl = results['per_level'][height_km]

            try:
                prs = prs_lv[lv]
                th  = th_lv[lv]
                qv  = qv_lv[lv]
                qr  = qr_lv[lv]
                crw = crw_lv[lv]

                temperature = mpcalc.temperature_from_potential_temperature(
                    prs * units.Pa, th * units.K
                )
                air_density = mpcalc.density(
                    prs * units.Pa, temperature, mixing_ratio=qv * units('kg/kg')
                )

                # Number concentration: #/kg → #/m³
                Nt = (crw * air_density).magnitude

                rain_mask = (qr > EPS_Q) & (Nt > EPS_N)
                n_rainy = int(np.sum(rain_mask))

                if n_rainy == 0:
                    append_missing(lvl)
                    continue

                y_idx, x_idx = np.where(rain_mask)

                # Values at rainy points only (1-D arrays)
                rho_1d = air_density.magnitude[y_idx, x_idx]
                T_1d   = temperature.magnitude[y_idx, x_idx]
                p_1d   = prs[y_idx, x_idx]
                qv_1d  = qv[y_idx, x_idx]
                qr_1d  = qr[y_idx, x_idx]
                Nt_1d  = Nt[y_idx, x_idx]

                # Supersaturation diagnostic
                QSS_1d = mpcalc.saturation_mixing_ratio(
                    p_1d * units.Pa, T_1d * units.K
                ).magnitude
                supersat_counts[height_km]['n_supersat'] += int(np.sum(qv_1d / QSS_1d - 1.0 > 0.0))
                supersat_counts[height_km]['n_rainy']    += n_rainy

                # Gamma DSD parameters
                if scheme == '3m':
                    Z_1d = zrw_lv[lv][y_idx, x_idx] * rho_1d   # m⁶/kg → m⁶/m³
                    alpha_1d = solve_alpha(rhoa=rho_1d, cx=CX, q=qr_1d, Ntx=Nt_1d, Z=Z_1d)
                else:
                    alpha_1d = np.zeros_like(qr_1d)

                lamda_1d = cal_lamda(rhoa=rho_1d, q=qr_1d, Ntx=Nt_1d, cx=CX, alpha=alpha_1d)
                N0_1d    = cal_N0(rhoa=rho_1d, q=qr_1d, Ntx=Nt_1d, cx=CX, alpha=alpha_1d)

                QREVP_1d, COOL_1d = calc_evap(rho=rho_1d, T=T_1d, p=p_1d, qv=qv_1d,
                                              N0=N0_1d, lamda=lamda_1d, mu=alpha_1d)

                # Per second → per minute
                QREVP_rainy = QREVP_1d * 60.0
                COOL_rainy  = COOL_1d  * 60.0

                files_with_rain[height_km] += 1
                lvl['QREVP_mean'].append(np.nanmean(QREVP_rainy))
                lvl['COOL_RATE_mean'].append(np.nanmean(COOL_rainy))

            except Exception as e:
                print(f'    ERROR at file {file_idx}, level {height_km:.2f} km: {e}')
                append_missing(lvl)

        cm1.close()

    print('    Rainy points by level, all files:')
    for height_km in level_heights:
        sc = supersat_counts[height_km]
        if sc['n_rainy'] > 0:
            pct = 100.0 * sc['n_supersat'] / sc['n_rainy']
            print(f'      {height_km:.2f} km : {sc["n_rainy"]:>10,} rainy pts in '
                  f'{files_with_rain[height_km]}/{len(files_to_process)} files | '
                  f'supersaturated (S > 0): {sc["n_supersat"]:>8,} ({pct:.2f}%)')
        else:
            print(f'      {height_km:.2f} km : no rainy points across all files')

    print(f'    Processed {len(files_to_process)} files across {len(level_heights)} levels')
    return results


def process_all_members():
    """Process every discovered run; return {run_id: results}."""
    runs = discover_runs(BASE_DIR)
    all_data = {}

    print('\n' + '='*80)
    print('PROCESSING ALL MEMBERS')
    print('='*80)

    for run_info in runs:
        result = process_member(run_info)
        all_data[result['run_id']] = result

    print(f'\nSuccessfully processed {len(all_data)} members')
    return all_data


# ══ PLOTTED VALUES ════════════════════════════════════════════════════════════

def build_plot_table(all_data):
    """One row per (member, level): time average of the rainy-point means (the plotted values)."""
    rows = []
    for run_id, data in all_data.items():
        for height_km, lvl in data['per_level'].items():
            qrevp_vals = [v for v in lvl['QREVP_mean']     if not np.isnan(v)]
            cool_vals  = [v for v in lvl['COOL_RATE_mean'] if not np.isnan(v)]
            if not qrevp_vals or not cool_vals:
                continue
            rows.append({
                'run_id':         run_id,
                'scheme':         data['scheme'],
                'event':          data['event'],
                'member':         data['member'],
                'height_km':      height_km,
                'QREVP_mean':     np.mean(qrevp_vals),
                'COOL_RATE_mean': np.mean(cool_vals),
                'n_files_with_rain': len(qrevp_vals),
            })
    return pd.DataFrame(rows)


def save_plot_table(df):
    """Save the plotted values to CSV."""
    csv_path = output_dir / 'violin_plot_values.csv'
    df.to_csv(csv_path, index=False, float_format='%.6e')
    print(f'\nCSV saved: {csv_path}  ({len(df)} rows)')


# ══ PLOT ══════════════════════════════════════════════════════════════════════

def plot_mean_violins_by_scheme(df):
    """
    Violins grouped by level, [2M | 3M] per level: QREVP (top), COOL_RATE
    (bottom). Median bar only; every member is a jittered marker shaped by event.
    """
    print('\nGenerating violin plot: 2M vs 3M by level...')

    if df.empty:
        print('  No data available for violin plot; skipping.')
        return

    heights  = sorted(df['height_km'].unique())
    n_levels = len(heights)
    n_2m     = df[df['scheme'] == '2m']['run_id'].nunique()
    n_3m     = df[df['scheme'] == '3m']['run_id'].nunique()

    fig, axes = plt.subplots(2, 1, figsize=(4 * n_levels, 10), sharex=True)
    fig.suptitle(
        f'Rainy-Point Mean Evaporation & Cooling Rate by Level: 2M (N={n_2m}) vs 3M (N={n_3m})',
        fontsize=14, fontweight='bold', y=0.99
    )

    GROUP_GAP = 0.9   # extra space between levels, in violin widths
    for ax, var, ylabel in zip(axes,
                                ['QREVP_mean',        'COOL_RATE_mean'],
                                ['QREVP (kg/kg/min)', 'Cooling Rate (K/min)']):
        rng = np.random.default_rng(0)   # fixed seed: same jitter in both panels
        ticks, ticklabels, group_label_x = [], [], []
        x = 1.0
        for gi, h in enumerate(heights):
            if gi:
                ax.axvline(x - 0.5 + GROUP_GAP / 2, color='0.75', linewidth=1, zorder=1)
                x += GROUP_GAP
            start = x
            for scheme in ('2m', '3m'):
                sel    = df[(df['height_km'] == h) & (df['scheme'] == scheme)]
                vals   = sel[var].to_numpy(dtype=float)
                ok     = np.isfinite(vals)
                vals   = vals[ok]
                events = sel['event'].to_numpy()[ok]
                if vals.size == 0:
                    continue
                c = COLORS[scheme]
                if vals.size > 1 and np.ptp(vals) > 0:   # a KDE needs spread
                    parts = ax.violinplot([vals], positions=[x], widths=0.65,
                                          showmeans=False, showmedians=False,
                                          showextrema=False)
                    for body in parts['bodies']:
                        body.set_facecolor(c)
                        body.set_alpha(0.25)
                        body.set_edgecolor(c)
                        body.set_linewidth(1.5)
                ax.hlines(float(np.median(vals)), x - 0.24, x + 0.24,
                          color=c, linewidth=2.5, zorder=4)
                jitter = rng.uniform(-0.09, 0.09, size=vals.size)
                for ev in np.unique(events):
                    m = events == ev
                    ax.scatter(x + jitter[m], vals[m], s=46, color=c, alpha=0.85,
                               marker=EVENT_MARKERS.get(ev, 's'),
                               edgecolors='white', linewidths=0.9, zorder=5)
                ticks.append(x)
                ticklabels.append(f'{scheme.upper()}\n(n={vals.size})')
                x += 1
            group_label_x.append(((start + x - 1) / 2, f'{h:.2f} km AGL'))

        ax.set_ylabel(ylabel, fontweight='bold', fontsize=13)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax.set_axisbelow(True)

    # Shared x-axis: ticks, level labels and limits set once, on the bottom panel
    ax = axes[-1]
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=11, fontweight='bold')
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for gx, label in group_label_x:
        ax.text(gx, -0.145, label, transform=trans, ha='center', va='top',
                fontsize=12, fontweight='bold')
    ax.set_xlim(0.4, x - 0.4)

    # Marker key (event); scheme is given by color and the tick labels
    present = set(df['event'])
    handles = [Line2D([], [], linestyle='', marker=mk, markersize=8,
                      markerfacecolor='0.45', markeredgecolor='white',
                      label=EVENT_LABELS.get(ev, ev))
               for ev, mk in EVENT_MARKERS.items() if ev in present]
    axes[0].legend(handles=handles, fontsize=10, framealpha=0.9)

    plt.tight_layout()

    fname = 'violinplot_mean_by_scheme_by_level.png'
    plt.savefig(output_dir / fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  ✓ Saved: {fname}')


# ══ MAIN ══════════════════════════════════════════════════════════════════════

def main():
    print('\n' + '='*80)
    print('EVAPORATION & COOLING BY LEVEL: 2M vs 3M MICROPHYSICS')
    print('='*80)
    print(f'Output directory: {output_dir}')
    print(f'Target heights  : {TARGET_HEIGHTS_KM} km')
    print(f'File range      : {FILE_START}-{FILE_END}')

    all_data = process_all_members()
    if len(all_data) == 0:
        print('ERROR: No data processed')
        return

    df = build_plot_table(all_data)
    save_plot_table(df)
    plot_mean_violins_by_scheme(df)

    print('\n' + '='*80)
    print('COMPLETE')
    print('='*80)
    print(f'Outputs in {output_dir}/:')
    print('  violinplot_mean_by_scheme_by_level.png')
    print('  violin_plot_values.csv')


if __name__ == '__main__':
    main()

# Effects of Multi-Moment Microphysics on Tornado Production and ZDR Column Behavior in Ensemble Simulations of Supercells

Code to reproduce the figures in this paper.

## Scripts

- `tlv_detection.py`: detects + tracks tornado-like vortices (TLVs) in the CM1 output
- `zdr_column_detection.py`: detects + tracks ZDR columns in CR-SIM data
- `zdr_column_genesis_rates.py`: ZDR column changes around TLV genesis (2M vs 3M) 
- `zdr_genesis_3d.py`: 3D view of the ZDR column around genesis
- `zdr_tlv_member_violins.py`: Violin plots of ZDR, TLV characteristics across-ensemble
- `coldpool_paper_figures.py`: cold pool figures 
- `evaporation_violins_by_level.py`: Evaporation by height, across-ensemble violins (2M vs 3M) 
- `rain_d0_histogram_2m_vs_3m.py`: rain median drop diameter (D0), 2M vs 3M 

## CR-SIM setup

Synthetic radar variables were computed with [CR-SIM v4.0](https://github.com/marikooue/CR-SIM), using Ted Mansell's
version with NSSL 2- and 3-moment microphysics support
([github.com/MicroTed/CR-SIM](https://github.com/MicroTed/CR-SIM), `develop`
branch, commit `9aa0423`, 25 Jun 2025). The source code was unmodified; only
build files were changed for local compilation. 

The CR-SIM input file is [PARAMETERS_4.0_ted_fullres](PARAMETERS_4.0_ted_fullres).


## CM1 model setup

### Model code

All simulations used CM1 r21.1 in the development version "cloudmod"
([github.com/MicroTed/cloudmod](https://github.com/MicroTed/cloudmod)),
commit `c59e1c2` (9 Oct 2025). The source code was unmodified; only the
Makefile was edited for local compiler settings.

### Namelist

[namelist.input](namelist.input) is the namelist for the NSSL two-moment (2M)
runs. For the three-moment (3M) runs, set `nssl_3moment = .true.`.

All ensemble members used the same namelist (bar 2M/3M changes); members differ only in their
input sounding 

### Input soundings

[V2input_soundings.zip](V2input_soundings.zip) contains the input soundings for
all ensemble members, named `input_sounding_<environment>_<member>`:

- `torV2` = tornadic environment, `ntV2` = nontornadic environment
- `n00`–`n14` = ensemble member

For example, `input_sounding_ntV2_n11` is the sounding for nontornadic
member 11. Each member's sounding was shared by its 2M and 3M runs.

### Running CM1

CM1 reads files named exactly `namelist.input` and `input_sounding`. Unzip
the soundings, then copy the one you want into your run folder and rename it:

    unzip V2input_soundings.zip
    cp input_sounding_torV2_n00 /path/to/run/input_sounding

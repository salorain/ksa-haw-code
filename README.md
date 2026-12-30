# High-altitude wind resource of Saudi Arabia from ERA5 (2005–2024)

Python scripts that download ERA5 pressure-level data, interpolate them to eight heights between 500
and 5,000 m above ground, and compute air density and the yield of a normalized airborne power curve.
Further scripts determine the yield that is lost through single choices of a site screening, test a
criterion for the density correction, and compare ERA5 with the soundings of the Saudi radiosonde
stations.

This repository contains the code and the two boundary files that it needs. It does not contain data
or results.

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Downloading ERA5 needs a free account at the Copernicus Climate Data Store, the ERA5 license
accepted on the dataset pages, and a file `~/.cdsapirc`:

```
url: https://cds.climate.copernicus.eu/api
key: <your personal access token>
```

## Workflow

Run the scripts from the repository folder, in order. Settings (domain, period, levels, heights,
power curves, ranking criteria) are in `config.yaml`. Every script lists its output files at the top.

| Step | Script | What it does | Where it writes |
|---|---|---|---|
| 1 | `01_download_era5.py all` | ERA5 z, t, r, u, v on 19 pressure levels, 3-hourly, one request per variable and month; invariant fields | `data/raw/`, `data/era5_invariant_ksa.nc` |
| 2 | `02_extract.py all` | Heights above ground, linear interpolation (relative humidity in log-pressure), moist-air density, power curves with and without density correction; monthly running sums and wind-speed histograms; 3-hourly u, v, density at 1,000 m | `data/monthly_stats/`, `data/series/` |
| 3 | `03_vertical.py` | National and regional profiles, supply curves, threshold screening, required altitude, best layer under operating ceilings, power-curve sensitivity, Weibull check | `outputs/tables/`, `outputs/fields/` |
| 4 | `04_timing_reliability.py` | Seasonal shares, diurnal cycle and night share, interannual variability and P90, trends with false-discovery-rate control, zero-output spells | `outputs/tables/`, `outputs/fields/` |
| 5 | `05_complementarity_ranking.py` | Correlation against distance, regional correlation, TOPSIS ranking with weight uncertainty, portfolios | `outputs/tables/` |
| 6 | `06_figures.py` | Plain figures from the outputs of steps 3–5, for checking | `outputs/figures/` |
| 7 | `07_screening_height.py` | Agreement of the yield maps between heights, yield lost by sites selected at another height, density penalty and density deficit, definition of the cut-out, robustness | `outputs/tables/` |
| 8 | `08_sensitivity.py` | The comparison of 500 and 1,000 m for other power curves and for the wind power density; heights of 200–400 m for one month, which needs the raw files of that month | `outputs/tables/` |
| 9 | `09_general_criteria.py` | Yield lost between all pairs of heights and through each choice (height, device, density, period, quantity), effect of errors in the ERA5 wind, elasticity criterion for the density correction, other shapes of the power curve | `outputs/tables/` |
| 10 | `10_radiosonde.py` | Soundings of the Saudi stations of the Integrated Global Radiosonde Archive (IGRA, version 2): download (about 230 MB), wind speed and density at fixed heights above the station, test of the interpolation | `data/igra/`, `outputs/radiosonde/` |
| 11 | `11_radiosonde_comparison.py` | ERA5 against the soundings at the same times at 1,000 m, scaled means at the other heights, density criterion on measured profiles | `outputs/tables/` |

`haw_core.py` holds the shared functions: physics, interpolation, geography, statistics, and the
readers of the monthly statistics and series.

Approximate resources for 2005–2024: about 75 GB of downloads, or about 320 MB per month (raw files
are deleted after step 2 when `delete_raw_after_extraction: true`), 1 GB of monthly statistics, 2.6 GB
of series, and a few minutes for steps 3–11 on a laptop. Set `delete_raw_after_extraction: false` in
`config.yaml` to keep the raw files. Step 8 needs those of January 2024 for the heights below 500 m,
and step 11 uses them, if present, to compare the two sounding hours at 500 and 1,000 m.

Step 2 was tested on one month, and steps 3–11 on the full period.

## Conventions

- **Nominal** (speed-only) yield applies the power curve to the wind speed, as in Song et al. (2026,
  *Atmosphere* 17, 1065).
  **Density-corrected** yield applies it to v (ρ/1.225)^(1/3) (IEC 61400-12-1).
- Full-load hours (FLH) = mean normalized power × 8,760 h, computed from the 3-hourly samples.
- National statistics are weighted by the area of each 0.25° cell inside the border. A cell is
  eligible for siting when at least half of it lies inside the country and its ERA5 land-sea mask is
  at least 0.5.
- Diurnal, calm-spell, and portfolio statistics exist only at `series_heights_m` (1,000 m). To obtain
  them at 500 m, set `series_heights_m: [500, 1000]` (steps 4 and 5 use the first height), delete
  `data/monthly_stats/` and `data/series/`, and run steps 1 to 5 again. The raw data must be
  downloaded again unless they were kept.
- The cut-in, rated, and cut-out limits of the density-corrected yield refer to the density-equivalent
  speed. Step 7 also computes a cut-out at a true speed of 30 m/s, and the density criterion of step 9
  is tested with a cut-out at the true speed.
- Step 9 uses wind-speed histograms (0.5 m/s bins, five speeds per bin) and monthly mean densities for
  all power curves except the reference curve.
- All soundings launched at 00 and 12 UTC are used. Wind speed, not its components, is interpolated
  between the reported levels. ERA5 assimilates these soundings, so step 11 is a check of consistency
  and not an independent validation.

## Data sources

- ERA5 (Hersbach et al., 2020, https://doi.org/10.1002/qj.3803), distributed by the Copernicus Climate
  Change Service under the Copernicus license.
- Integrated Global Radiosonde Archive, version 2 (Durre et al., 2016,
  https://doi.org/10.7289/V5X63K0Q), NOAA National Centers for Environmental Information.
- Boundaries from Natural Earth, 1:10 m (public domain), in `boundaries/`.

## Citation

Details will be added after publication.

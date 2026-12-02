# High-altitude wind resource of Saudi Arabia from ERA5 (2005–2024)

Minimal code for the article *A two-layer high-altitude wind resource over Saudi Arabia:
density-corrected, height-resolved assessment for airborne wind energy*. The scripts download
ERA5 pressure-level data, interpolate them to eight heights between 500 and 5,000 m above
ground, compute air density and the yield of a normalized airborne power curve, and reproduce
every table of the article and the data behind every figure.

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Downloading ERA5 needs a free account at the Copernicus Climate Data Store, the ERA5 licence
accepted on the dataset pages, and a file `~/.cdsapirc`:

```
url: https://cds.climate.copernicus.eu/api
key: <your personal access token>
```

## Workflow

Run the scripts from the repository folder, in order. Settings (domain, period, levels,
heights, power curves, ranking criteria) are in `config.yaml`.

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_download_era5.py all` | ERA5 z, t, r, u, v on 19 pressure levels, 3-hourly, one request per variable and month; invariant fields | `data/raw/`, `data/era5_invariant_ksa.nc` |
| 2 | `02_extract.py all` | Heights above ground, linear interpolation (RH log-pressure), moist-air density, power curves with and without density correction; monthly running sums and wind-speed histograms; 3-hourly u, v, density at 1,000 m | `data/monthly_stats/`, `data/series/` |
| 3 | `03_vertical.py` | Kingdom and regional profiles, supply curves, threshold screening, required altitude, best layer under operating ceilings, power-curve sensitivity, Weibull check | Tables 2–4 and 10; Figures 3–7 |
| 4 | `04_timing_reliability.py` | Seasonal shares, diurnal cycle and night share, interannual CoV and P90, Theil–Sen / Mann–Kendall trends with false-discovery-rate control, zero-output spells | Tables 5–7; Figures 8–9; energy by direction (Figure 12) |
| 5 | `05_complementarity_ranking.py` | Correlation against distance, regional correlation, TOPSIS ranking with weight uncertainty, candidate sites, portfolios | Tables 8–9; Figures 10–11 |
| 6 | `06_figures.py` | Plain versions of the main figures from the outputs of steps 3–5 | `outputs/figures/` |

`haw_core.py` holds the shared functions: physics, interpolation, geography, statistics, and
the readers of the monthly statistics and series.

Approximate resources for 2005–2024: about 75 GB of downloads, or about 320 MB per month (raw files are deleted after
step 2 when `delete_raw_after_extraction: true`), 1 GB of monthly statistics, 2.6 GB of series,
and a few minutes for steps 3–6 on a laptop.

## Conventions

- **Nominal** yield applies the power curve to the wind speed (convention of the reference
  framework, Song et al., 2026). **Density-corrected** yield applies it to v (ρ/1.225)^(1/3)
  (IEC 61400-12-1); this is the headline value for Saudi Arabia.
- Full-load hours (FLH) = mean normalized power × 8,760 h, computed from the 3-hourly samples.
- Kingdom statistics are weighted by the area of each 0.25° cell inside the border
  (Natural Earth 1:10 m, in `boundaries/`). A cell is eligible for siting when at least half of
  it lies inside the Kingdom and its ERA5 land-sea mask is at least 0.5.
- Diurnal, calm-spell and portfolio statistics exist only at `series_heights_m` (1,000 m).
  Add 500 to that list and re-run steps 2, 4 and 5 to obtain them at 500 m.

## Reproducibility check

Step 2 run on January 2024 reproduces the monthly statistics used in the article to float32
rounding. Step 3 run on the 240 monthly files reproduces Tables 2–4 and 10 exactly (for
example, Kingdom-mean density-corrected FLH of 1,078.9 h at 500 m and 807.6 h at 1,000 m).
Steps 4 and 5 give results identical to the full processing chain used for the article when
both are run on the same input months.

## Data

ERA5 (Hersbach et al., 2020) is distributed by the Copernicus Climate Change Service under the
Copernicus licence; it is not redistributed here. Boundaries are from Natural Earth (public
domain). The derived tables and gridded fields of the article are in `outputs/` of the
release archive.

## Citation

Please cite the article (details to be added after publication) and this repository.

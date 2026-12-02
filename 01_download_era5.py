"""Step 1. Download ERA5 from the Copernicus Climate Data Store (CDS).

Pressure-level fields (z, t, r, u, v) on 19 levels, 3-hourly, for the Saudi box,
one request per variable and month (the CDS refuses larger requests), plus the
invariant fields (surface geopotential, land-sea mask, sub-grid orography).

Requires a CDS account, the ERA5 licence accepted on the dataset pages, and
~/.cdsapirc with:
    url: https://cds.climate.copernicus.eu/api
    key: <personal access token>

    python 01_download_era5.py invariant
    python 01_download_era5.py month 2024 1
    python 01_download_era5.py all            # whole period, skips files already present
"""
import argparse
import shutil
import time
import zipfile

from haw_core import days_in_month, load_config

SHORT = {"geopotential": "z", "temperature": "t", "relative_humidity": "r",
         "u_component_of_wind": "u", "v_component_of_wind": "v"}


def retrieve(dataset, request, target, retries=5):
    import cdsapi
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    for attempt in range(retries):
        try:
            cdsapi.Client(quiet=True).retrieve(dataset, request).download(str(part))
            if zipfile.is_zipfile(part):                      # the CDS sometimes zips netCDF
                with zipfile.ZipFile(part) as z, z.open(z.namelist()[0]) as src, \
                        open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                part.unlink()
            else:
                part.replace(target)
            return
        except Exception as exc:                              # queue or network error
            print(f"{target.name}: attempt {attempt + 1} failed ({exc})")
            time.sleep(min(600, 30 * 2 ** attempt))
    raise RuntimeError(f"giving up on {target}")


def invariant(cfg):
    retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"],
        "variable": ["geopotential", "land_sea_mask", "standard_deviation_of_orography"],
        "year": ["2020"], "month": ["01"], "day": ["01"], "time": ["00:00"],
        "data_format": "netcdf", "download_format": "unarchived",
        "area": cfg["domain"]["area"]}, cfg.path("invariant_file"))


def month(cfg, y, m):
    e = cfg["era5"]
    if cfg.stats_file(y, m).exists():                        # already extracted
        return
    for var in e["variables"]:
        retrieve("reanalysis-era5-pressure-levels", {
            "product_type": ["reanalysis"], "variable": [var],
            "year": [f"{y:04d}"], "month": [f"{m:02d}"], "day": days_in_month(y, m),
            "time": [f"{h:02d}:00" for h in e["hours"]],
            "pressure_level": [str(p) for p in e["pressure_levels"]],
            "data_format": "netcdf", "download_format": "unarchived",
            "area": cfg["domain"]["area"]}, cfg.raw_file(y, m, SHORT[var]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["invariant", "month", "all"])
    ap.add_argument("year", nargs="?", type=int)
    ap.add_argument("month", nargs="?", type=int)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.what == "invariant":
        invariant(cfg)
    elif a.what == "month":
        month(cfg, a.year, a.month)
    else:
        invariant(cfg)
        for y, m in cfg.months():
            month(cfg, y, m)

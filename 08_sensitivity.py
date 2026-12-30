"""Step 8. Does the screening result depend on the device, and does 500 m stand for lower heights?

Run after 03_vertical.py. Section A uses the monthly statistics of all months (one pass, about
one minute). Section B needs the raw pressure-level files of one month (default 2024-01), which
step 2 deletes when delete_raw_after_extraction is true; it is skipped when they are missing.

Outputs in outputs/tables:
  sensitivity_power_curve      500 m against 1,000 m for the power curves of config.yaml, for a curve
                               with a rated speed of 10 m/s, for the wind power density, and for the
                               density-corrected yield: national means, overlap of the best cells,
                               yield lost at 500 m by sites chosen at 1,000 m
  sensitivity_low_heights      the same comparison at 200 to 1,000 m for one month

    python 08_sensitivity.py [YYYY-MM]
"""
import sys

import numpy as np
import pandas as pd
import xarray as xr

import haw_core as hc

cfg = hc.load_config()
grid = hc.Grid(cfg)
cube = hc.load_monthly_cube(cfg)
hpy, rk = cfg["analysis"]["hours_per_year"], cfg["ranking"]
H = list(cfg["analysis"]["target_heights_m"])
i5, i10 = H.index(500), H.index(1000)
la, lo, shape = grid.LAT.ravel(), grid.LON.ravel(), grid.LAT.shape
cells = np.where(grid.eligible.ravel())[0]
SPACINGS = (0, 50, 75, 100, 150)                           # km
LOW_RATED = dict(cut_in=3, rated=10, cut_out=25)           # m/s, evaluated from the histograms
tab = lambda name: cfg.out("tables", f"{name}.csv")


def order(field):
    return cells[np.argsort(-field.ravel()[cells], kind="stable")]


def overlap(a, b, pct):
    n = int(round(pct / 100 * cells.size))
    return 100 * np.intersect1d(order(a)[:n], order(b)[:n]).size / n


def loss(chosen_on, delivered, km=rk["min_spacing_km"]):
    """Yield lost (%) by the best sites of one map relative to the best sites of the delivered map."""
    pick = lambda f: hc.thin_by_distance(order(f), la, lo, rk["n_candidates"], km)
    d = delivered.ravel()
    return 100 * (1 - d[pick(chosen_on)].mean() / d[pick(delivered)].mean())


# ================================================================ A. power curves ==
acc, co = hc.sum_monthly(cfg, ["n", "s_cf"])
hist = None
for y, m in cfg.months():
    with xr.open_dataset(cfg.stats_file(y, m)) as d:
        h, low = d["hist"].values[[i5, i10]].astype(np.float64), d["bin_lower"].values
        hist = h if hist is None else hist + h
mid = low + cfg["analysis"]["hist_bin_width"] / 2
low_rated = np.tensordot(hc.normalized_power(mid, **LOW_RATED), hist, axes=(0, 1)) / hist.sum(1) * hpy

ns = cube["nsteps"]
yields = {name: acc["s_cf"][k] / acc["n"] * hpy for k, name in enumerate(co["curve"])}
maps = {k: (v[i5], v[i10]) for k, v in yields.items()}
maps["low_rated"] = tuple(low_rated)
wpd, corr = hc.wavg(cube["wpd"], ns), hc.wavg(cube["cf_rho"], ns) * hpy
maps["wind power density (W/m2)"] = (wpd[i5], wpd[i10])
maps["density-corrected yield, reference curve"] = (corr[i5], corr[i10])
rows = []
for name, (a, b) in maps.items():
    x = [loss(b, a, km) for km in SPACINGS]
    rows.append(dict(case=name, mean_500m=grid.kmean(a), mean_1000m=grid.kmean(b),
                     overlap_best5pct=overlap(a, b, 5), overlap_best10pct=overlap(a, b, 10),
                     loss_75km_pct=loss(b, a), loss_min_pct=min(x), loss_max_pct=max(x)))
a = pd.DataFrame(rows)
a.to_csv(tab("sensitivity_power_curve"), index=False)
print(a.round(1).to_string(index=False))
lowest = corr.argmin(axis=0)
print("lowest corrected yield, share of the Kingdom area (%):",
      {h: round(100 * float(grid.w[lowest == k].sum()), 1) for k, h in enumerate(H)})

# ================================================== B. heights below 500 m, one month ==
y, m = map(int, (sys.argv[1] if len(sys.argv) > 1 else "2024-01").split("-"))
var = dict(z="z", u="u", v="v", t="t", r="r")
files = {k: cfg.raw_file(y, m, k) for k in var}
if not all(f.exists() for f in files.values()):
    sys.exit(f"raw files of {y}-{m:02d} not found in {cfg.path('raw_dir')}: section B skipped")
HL = [200, 300, 400, 500, 1000]
raw = {k: hc.standardize(xr.open_dataset(f)) for k, f in files.items()}
lev, nt = raw["z"].level.values * 100.0, raw["z"].sizes["time"]
time = raw["z"].time.values
zs = hc.open_invariant(cfg).zs.values
cf = np.empty((nt, len(HL)) + shape, np.float32)
for i in range(0, nt, 40):                                  # blocks of five days
    x = {k: raw[k][k].isel(time=slice(i, i + 40)).values for k in var}
    o, _ = hc.interp_to_agl(x["z"], zs, lev, x["u"], x["v"], x["t"], x["r"], HL, cfg["analysis"]["extrap_limit_m"])
    rho = hc.air_density(o["p"], o["t"], o["rh"])
    ws = np.hypot(o["u"], o["v"]).astype(np.float64)
    cf[i:i + 40] = hc.normalized_power(hc.density_equivalent_speed(ws, rho), **cfg.ref())
f = cf.mean(0, dtype=np.float64) * hpy
night = (hc.solar_elevation_deg(time, la, lo) < 0).reshape((nt,) + shape)
rows = []
for k, h in enumerate(HL):
    dark = (cf[:, k] * night).mean(0, dtype=np.float64) * hpy
    rows.append(dict(height_m=h, mean_yield_h=grid.kmean(f[k]), night_share_pct=100 * grid.kmean(dark) / grid.kmean(f[k]),
                     overlap5_with_500m=overlap(f[k], f[3], 5), overlap5_with_1000m=overlap(f[k], f[4], 5),
                     loss_if_chosen_at_500m=loss(f[3], f[k]), loss_if_chosen_at_1000m=loss(f[4], f[k])))
b = pd.DataFrame(rows)
b.to_csv(tab("sensitivity_low_heights"), index=False)
print(f"{y}-{m:02d}, night {100 * grid.kmean(night.mean(0)):.1f} % of the time")
print(b.round(1).to_string(index=False))

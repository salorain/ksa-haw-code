"""Step 4. Timing of the resource, interannual variability, trends and calm spells.

Seasonal statistics use the monthly statistics at all heights; diurnal, night-share,
direction and calm-spell statistics use the 3-hourly series at the series height.

Outputs in outputs/tables: seasonal_flh_equivalent_by_height, seasonal_system_value,
diurnal_month_hour_cf_<h>m, temporal_by_region, reliability_by_height,
annual_kingdom_flh_corrected, lull_statistics_<h>m; outputs/fields/timing.nc and
reliability.nc; outputs/headline_temporal.json and headline_reliability.json.

    python 04_timing_reliability.py
"""
import numpy as np
import pandas as pd
import xarray as xr

import haw_core as hc

cfg = hc.load_config()
grid = hc.Grid(cfg)
cube = hc.load_monthly_cube(cfg)
ns, hpy, years = cube["nsteps"], cfg["analysis"]["hours_per_year"], cfg.years()
H = np.array(cfg["analysis"]["target_heights_m"])
hs = int(cfg["analysis"]["series_heights_m"][0])
off = int(cfg["domain"]["local_utc_offset_h"])
SUM = [m - 1 for m in cfg["screening"]["summer_months"]]
DJF = [11, 0, 1]
tab = lambda name: cfg.out("tables", f"{name}.csv")
ref = cfg.ref()

# ================================================================= seasonal cycle ==
mc = hc.monthly(cube["cf_rho"], cube)                       # (12, height, lat, lon)
mw = np.array([ns[cube["month"] == m].sum() for m in range(1, 13)], float)
E = mc * mw[:, None, None, None]                            # relative energy per calendar month
kc = grid.kmean(mc)                                         # (12, height)
t = pd.DataFrame(kc * hpy, columns=[f"h{h}" for h in H])
t.insert(0, "month", np.arange(1, 13))
t.to_csv(tab("seasonal_flh_equivalent_by_height"), index=False)
sv = []
for i, h in enumerate(H):
    Ek = (E[:, i] * grid.w).sum(axis=(1, 2))
    sv.append(dict(height_m=h, summer_peak_share_pct=100 * Ek[SUM].sum() / Ek.sum(),
                   winter_DJF_share_pct=100 * Ek[DJF].sum() / Ek.sum(),
                   time_share_summer_pct=100 * mw[SUM].sum() / mw.sum(),
                   max_to_min_month_ratio=kc[:, i].max() / kc[:, i].min(),
                   peak_month=int(np.argmax(kc[:, i]) + 1), trough_month=int(np.argmin(kc[:, i]) + 1),
                   summer_cf_pct=100 * (kc[SUM, i] * mw[SUM]).sum() / mw[SUM].sum(),
                   winter_cf_pct=100 * (kc[DJF, i] * mw[DJF]).sum() / mw[DJF].sum()))
sv = pd.DataFrame(sv)
sv.to_csv(tab("seasonal_system_value"), index=False)
summer_share = E[SUM].sum(0) / E.sum(0)                     # (height, lat, lon)

# ====================================== diurnal cycle, night share and direction ==
# one pass over the series files; sums kept per in-Kingdom cell
cells = np.where(grid.inside.ravel())[0]
lat_c, lon_c = grid.LAT.ravel()[cells], grid.LON.ravel()[cells]
nc = cells.size
d_cf = np.zeros((12, 8, nc))
d_n = np.zeros((12, 8))
e_night, e_all, n_night, n_all = (np.zeros(nc) for _ in range(4))
dir_e = np.zeros((16, nc))
for y, m in cfg.months():
    with xr.open_dataset(cfg.series_file(y, m)) as d:
        n = d.sizes["time"]
        u = d["u"].values[:, 0].reshape(n, -1)[:, cells].astype(np.float32)
        v = d["v"].values[:, 0].reshape(n, -1)[:, cells].astype(np.float32)
        rho = d["rho"].values[:, 0].reshape(n, -1)[:, cells].astype(np.float32)
        tt = d["time"].values.astype("datetime64[s]")
    cfr = hc.normalized_power(np.hypot(u, v) * np.cbrt(rho / hc.RHO_STD), ref["cut_in"], ref["rated"], ref["cut_out"])
    k3 = ((tt - tt.astype("datetime64[D]")).astype(int) // 3600 // 3).astype(int)    # UTC hour / 3
    for k in range(8):
        d_cf[m - 1, k] += cfr[k3 == k].sum(0)
        d_n[m - 1, k] += (k3 == k).sum()
    night = hc.solar_elevation_deg(tt, lat_c, lon_c) < 0
    e_night += (cfr * night).sum(0)
    e_all += cfr.sum(0)
    n_night += night.sum(0)
    n_all += n
    sector = (np.floor(((270.0 - np.degrees(np.arctan2(v, u))) % 360.0 + 11.25) / 22.5) % 16).astype(int)
    for k in range(16):
        dir_e[k] += np.where(sector == k, cfr, 0.0).sum(0)


def to_grid(x):
    g = np.full(x.shape[:-1] + (grid.LAT.size,), np.nan)
    g[..., cells] = x
    return g.reshape(x.shape[:-1] + grid.LAT.shape)


mh = to_grid(d_cf / d_n[..., None])                         # (12, 8, lat, lon)
night_e, night_t = to_grid(e_night / e_all), to_grid(n_night / n_all)
np.savez(cfg.path("cache_dir") / "diurnal.npz", night_energy_share=night_e, dir_energy=to_grid(dir_e))
local = (np.arange(8) * 3 + off) % 24
order = np.argsort(local)
kmh = grid.kmean(np.nan_to_num(mh))
dt = pd.DataFrame(kmh[:, order], columns=[f"{x:02d}h_local" for x in local[order]])
dt.insert(0, "month", np.arange(1, 13))
dt.to_csv(tab(f"diurnal_month_hour_cf_{hs}m"), index=False)
ann_d = to_grid(d_cf.sum(0) / d_n.sum(0)[:, None])          # (8, lat, lon)
reg = []
for name in grid.region_names:
    s = (grid.region == name) & grid.inside
    a = grid.area[s]
    ga = lambda f: to_grid(f)[s]
    row = dict(region=name,
               night_energy_share_pct=100 * (ga(e_night) * a).sum() / (ga(e_all) * a).sum(),
               night_time_share_pct=100 * (night_t[s] * a).sum() / a.sum())
    row.update({f"cf_{local[j]:02d}h_local": (ann_d[j][s] * a).sum() / a.sum() for j in order})
    row.update({f"summer_share_h{h}_pct": 100 * (E[SUM, i][:, s] * a).sum() / (E[:, i].sum(0)[s] * a).sum()
                for i, h in enumerate(H)})
    reg.append(row)
pd.DataFrame(reg).to_csv(tab("temporal_by_region"), index=False)
kd = grid.kmean(np.nan_to_num(ann_d))
w_in = grid.w.ravel()[cells]
hc.save_json(cfg.out("headline_temporal.json"), dict(
    series_height_m=hs, seasonal=sv.to_dict(orient="records"),
    kingdom_diurnal_cf_by_local_hour={int(local[j]): kd[j] for j in order},
    kingdom_night_energy_share_pct=100 * (e_night * w_in).sum() / (e_all * w_in).sum(),
    kingdom_night_time_share_pct=100 * grid.kmean(np.nan_to_num(night_t)),
    night_energy_share_cells_p05_p50_p95=100 * grid.kquant(night_e, [0.05, 0.5, 0.95])))

# ================================================ interannual variability, trends ==
ann = hc.annual(cube["cf_rho"], cube, years) * hpy          # (year, height, lat, lon)
ann_ws = hc.annual(cube["ws"], cube, years)
mean = ann.mean(0)
cov = ann.std(0, ddof=1) / mean
p90 = np.quantile(ann, 0.10, axis=0)
yrs = years.astype(float)
ins = grid.inside
trend, sig = np.full(mean.shape, np.nan), np.zeros(mean.shape)
rows = []
for i, h in enumerate(H):
    y = ann[:, i][:, ins]
    s, p = hc.theil_sen_mk(y, yrs)
    p_tf, r1 = hc.tfpw_mk(y, yrs)
    disc, disc_tf = hc.fdr_bh(p), hc.fdr_bh(p_tf)
    rel = 1000 * s / mean[i][ins]                            # % per decade
    trend[i][ins], sig[i][ins] = rel, disc
    wi = grid.w[ins]
    k = grid.kmean(ann[:, i])
    ks, kp = hc.theil_sen_mk(k[:, None], yrs)
    kws, kwp = hc.theil_sen_mk(grid.kmean(ann_ws[:, i])[:, None], yrs)
    qc = grid.kquant(cov[i], [0.05, 0.5, 0.95])
    rows.append(dict(height_m=h, cov_interannual_pct_p05=100 * qc[0], cov_interannual_pct_median=100 * qc[1],
                     cov_interannual_pct_p95=100 * qc[2],
                     p90_over_p50_median=float(grid.kquant(p90[i] / np.median(ann[:, i], axis=0), 0.5)),
                     kingdom_flh_trend_pct_per_decade=1000 * ks[0] / k.mean(), kingdom_flh_trend_p=kp[0],
                     kingdom_ws_trend_ms_per_decade=10 * kws[0], kingdom_ws_trend_p=kwp[0],
                     pct_area_local_p_lt_0_05=100 * wi[p < 0.05].sum(),
                     pct_area_fdr_significant=100 * wi[disc].sum(),
                     pct_area_fdr_significant_tfpw=100 * wi[disc_tf].sum(),
                     pct_area_positive_slope=100 * wi[s > 0].sum(),
                     cell_trend_pct_per_decade_p05=hc.wquantile(rel, wi, 0.05),
                     cell_trend_pct_per_decade_median=hc.wquantile(rel, wi, 0.5),
                     cell_trend_pct_per_decade_p95=hc.wquantile(rel, wi, 0.95),
                     median_lag1_autocorrelation=float(np.median(r1))))
pd.DataFrame(rows).to_csv(tab("reliability_by_height"), index=False)
ka = pd.DataFrame(grid.kmean(ann), columns=[f"h{h}" for h in H])
ka.insert(0, "year", years)
ka.to_csv(tab("annual_kingdom_flh_corrected"), index=False)

# ============================================== zero-output spells at the series height ==
S = hc.Series(cfg, grid)
step_h = 24.0 / len(cfg["era5"]["hours"])
keys = ("zero_frac", "low_frac", "mean_lull_h", "p95_lull_h", "max_lull_d", "frac_time_lull_gt24h", "n_lull_gt24h_per_yr")
lull = {k: np.full(S.cells.size, np.nan) for k in keys}
for c0 in range(0, S.cells.size, 400):
    cf = S.cf(slice(c0, c0 + 400))
    zero = cf <= 0.0
    lull["zero_frac"][c0:c0 + cf.shape[1]] = zero.mean(0)
    lull["low_frac"][c0:c0 + cf.shape[1]] = (cf < 0.10).mean(0)
    for j in range(cf.shape[1]):
        rl = hc.run_lengths(zero[:, j]) * step_h
        if rl.size:
            long = rl[rl > 24.0]
            lull["mean_lull_h"][c0 + j] = rl.mean()
            lull["p95_lull_h"][c0 + j] = np.quantile(rl, 0.95)
            lull["max_lull_d"][c0 + j] = rl.max() / 24.0
            lull["frac_time_lull_gt24h"][c0 + j] = long.sum() / (zero.shape[0] * step_h)
            lull["n_lull_gt24h_per_yr"][c0 + j] = long.size / len(years)
lg = {k: to_grid(v) for k, v in lull.items()}
lr = []
for k, v in lg.items():
    q = grid.kquant(v, [0.05, 0.5, 0.95])
    lr.append(dict(metric=k, kingdom_mean=grid.kmean(np.nan_to_num(v)), p05=q[0], median=q[1], p95=q[2]))
pd.DataFrame(lr).to_csv(tab(f"lull_statistics_{hs}m"), index=False)
hc.save_json(cfg.out("headline_reliability.json"), dict(by_height=rows, lulls=lr, series_height_m=hs))

HLL, LL = ("height", "latitude", "longitude"), ("latitude", "longitude")
xr.Dataset({"summer_share": (HLL, summer_share), "monthly_cf_corrected": (("month",) + HLL, mc),
            "diurnal_cf": (("month", "hour_utc") + LL, mh), "night_energy_share": (LL, night_e)},
           coords={"month": np.arange(1, 13), "hour_utc": np.arange(8) * 3, "height": H,
                   "latitude": grid.lat, "longitude": grid.lon}).astype(np.float32).to_netcdf(cfg.out("fields", "timing.nc"))
xr.Dataset({"flh_cov_interannual": (HLL, cov), "flh_p90": (HLL, p90),
            "flh_trend_pct_per_decade": (HLL, trend), "flh_trend_fdr_significant": (HLL, sig),
            "annual_flh_corrected": (("year",) + HLL, ann),
            **{k: (LL, v) for k, v in lg.items()}},
           coords={"year": years, "height": H, "latitude": grid.lat, "longitude": grid.lon}
           ).astype(np.float32).to_netcdf(cfg.out("fields", "reliability.nc"))
print(sv[["height_m", "summer_peak_share_pct", "winter_DJF_share_pct"]].round(1).to_string(index=False))
print(pd.DataFrame(rows)[["height_m", "cov_interannual_pct_median", "kingdom_flh_trend_pct_per_decade",
                          "pct_area_fdr_significant"]].round(2).to_string(index=False))

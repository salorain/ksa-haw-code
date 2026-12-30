#!/usr/bin/env python3
"""Step 11. ERA5 against the soundings of the Saudi radiosonde stations.

Run after 02_extract.py (monthly statistics and three-hourly series at 1,000 m) and 10_radiosonde.py.
ERA5 assimilates these soundings, so this is a check of consistency and not an independent validation.

ERA5 values are bilinear means of the cells around a station, at heights above the ERA5 terrain; the
soundings refer to the height above the station. Means of the soundings give equal weight to 00 and
12 UTC and weight the calendar months by their length. Three-hourly ERA5 data exist at 1,000 m only.
There, both are compared at the same times. For the other heights, the ERA5 means of all hours are taken
from the months in which the station made soundings and multiplied by the ERA5 ratio (mean at the times of
the soundings) / (mean of all hours) at 1,000 m, separately for wind speed and yield (columns era5_*_at_soundings).
Only soundings with wind and density at all eight heights are used.

Outputs in outputs/tables:
  radiosonde_profiles        wind speed, density and yield by station and height, measured and ERA5
  radiosonde_profiles_fine   measured wind speed from 100 m upward
  radiosonde_same_time       1,000 m at the same times: mean speed and yield, correlation, SD of the difference
  radiosonde_ratio           ERA5 / measured wind speed at 500 to 2,000 m, and the range of ERA5 around the station
  radiosonde_minimum         measured differences between 500, 1,000 and 1,500 m with 95% confidence intervals
  radiosonde_criterion       the elasticity criterion of step 9 against the full calculation, from soundings only
  radiosonde_choice          yield lost when the best three stations at one height are used at another
  radiosonde_hours_january   ERA5 ratio (00 and 12 UTC) / (all hours) at 500 and 1,000 m, January 2024
                             (only if the raw files of that month have been kept)

    python 11_radiosonde_comparison.py [--soundings outputs/radiosonde]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import haw_core as hc

ap = argparse.ArgumentParser()
ap.add_argument("--soundings", default="outputs/radiosonde")
src = Path(ap.parse_args().soundings)
cfg = hc.load_config()
inv = hc.open_invariant(cfg)
H = np.array(cfg["analysis"]["target_heights_m"])
hpy, ref = cfg["analysis"]["hours_per_year"], cfg.ref()
tab = lambda name: cfg.out("tables", f"{name}.csv")
st = pd.read_csv(src / "stations.csv")
NS = len(st)

# ================================================ ERA5 in the 3 x 3 cells around each station ==
glat, glon = inv.latitude.values, inv.longitude.values
j0 = np.array([np.abs(glat - a).argmin() for a in st.lat])
i0 = np.array([np.abs(glon - a).argmin() for a in st.lon])
J = j0[:, None] + np.repeat([-1, 0, 1], 3)
I = i0[:, None] + np.tile([-1, 0, 1], 3)
step = abs(glat[1] - glat[0])
W = (np.clip(1 - np.abs(glat[J] - st.lat.values[:, None]) / step, 0, None)
     * np.clip(1 - np.abs(glon[I] - st.lon.values[:, None]) / step, 0, None))        # bilinear weights
W /= W.sum(1, keepdims=True)
at = lambda a: (np.asarray(a, float) * W).sum(-1)
elev = at(inv.zs.values[J, I] / hc.G)

cache = cfg.path("cache_dir") / f"radiosonde_cells_{cfg.tag()}.npz"
if not cache.exists():
    ws, rho, cf, n, t, v1, r1 = [], [], [], [], [], [], []
    for y, m in cfg.months():
        with xr.open_dataset(cfg.stats_file(y, m)) as d:
            n.append(d["n"].values[:, J, I]); ws.append(d["s_ws"].values[:, J, I])
            rho.append(d["s_rho"].values[:, J, I]); cf.append(d["s_cf_rho_ref"].values[:, J, I])
        with xr.open_dataset(cfg.series_file(y, m)) as d:
            k = list(d.height.values).index(1000)
            v1.append(np.hypot(d["u"].values[:, k][:, J, I], d["v"].values[:, k][:, J, I]).astype(np.float32))
            r1.append(d["rho"].values[:, k][:, J, I].astype(np.float32))
            t.append(d.time.values.astype("datetime64[h]").astype(np.int64))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, n=np.stack(n), ws=np.stack(ws), rho=np.stack(rho), cf=np.stack(cf),
                        t=np.concatenate(t), v1=np.concatenate(v1), r1=np.concatenate(r1))
z = np.load(cache)
nm = z["n"].astype(float)                                  # month x height x station x cell
E_cells = (z["ws"].sum(0) / nm.sum(0))                     # mean speed of all hours, height x station x cell
E_month = {k: (z[k] / nm * W).sum(-1) for k in ("ws", "rho", "cf")}                # month x height x station

# ======================================================================== soundings ==
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
month = lambda t: t.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12
year = lambda t: t.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
power = lambda v, c=ref: hc.normalized_power(v, **c)
eqv = lambda v, r: v * np.cbrt(r / hc.RHO_STD)
et, e1000 = z["t"], at(z["v1"])                            # three-hourly ERA5 at 1,000 m: time, speed,
p1000 = at(power(eqv(z["v1"].astype(float), z["r1"])))     # and output of the reference curve, cell by cell as in the maps
S = []
for sid in st.id:
    d = np.load(src / f"soundings_{sid}.npz")
    k = [list(d["height"]).index(h) for h in H]
    v = np.where(d["speed"][:, k] >= 0, d["speed"][:, k] / 100.0, np.nan)
    r = np.where(d["density"][:, k] > 0, d["density"][:, k] / 1e4, np.nan)
    v[v >= 50] = np.nan                                    # gross errors
    fine = np.where((d["speed"] >= 0) & (d["speed"] < 5000), d["speed"] / 100.0, np.nan)
    S.append(dict(t=d["time"].astype(np.int64), v=v, r=r, all=np.isfinite(v).all(1) & np.isfinite(r).all(1), z=d["height"], fine=fine))


def balanced(x, t, hours=(0, 12)):
    """Means at the given hours (UTC), months weighted by their length, and the mean of these hours."""
    m, out = month(t), []
    for h in hours:
        a = np.array([x[(t % 24 == h) & (m == k)].mean() if ((t % 24 == h) & (m == k)).sum() >= 10 else np.nan for k in range(12)])
        g = np.isfinite(a)
        out.append((a[g] * DAYS[g]).sum() / DAYS[g].sum())
    return (*out, sum(out) / len(out))


rows, same, ratio, minimum = [], [], [], []
M_y, E_y = np.full((NS, H.size), np.nan), np.full((NS, H.size), np.nan)
ym = np.array([12 * (y - 1970) + m - 1 for y, m in cfg.months()])                    # months since January 1970
to_month = lambda t: t.astype("datetime64[h]").astype("datetime64[M]").astype(int)
for s, (S_, name) in enumerate(zip(S, st.name)):
    ok, t = S_["all"], S_["t"][S_["all"]]
    sp = np.array([balanced(S_["v"][ok, k], t) for k in range(H.size)])
    # ERA5: means of all hours in the months with soundings, then the step to the times of the soundings
    use = np.array([all(((to_month(t) == a) & (t % 24 == h)).sum() >= 5 for h in (0, 12)) for a in ym])
    cal = {k: np.stack([x[use & (ym % 12 == m), :, s].mean(0) for m in range(12)]) for k, x in E_month.items()}
    era = {k: (x * DAYS[:, None]).sum(0) / DAYS.sum() for k, x in cal.items()}
    i = list(H).index(1000)
    q = np.searchsorted(et, t).clip(0, et.size - 1)
    assert (et[q] == t).all()
    o, e = S_["v"][ok, i], e1000[q, s]
    step = {k: balanced(x[q, s], t)[2] / era[k][i] for k, x in (("ws", e1000), ("cf", p1000))}
    E_y[s] = hpy * era["cf"] * step["cf"]
    for k, h in enumerate(H):
        v, r = S_["v"][ok, k], S_["r"][ok, k]
        M_y[s, k] = hpy * balanced(power(eqv(v, r)), t)[2]
        rows.append(dict(id=st.id[s], station=name, lat=st.lat[s], lon=st.lon[s], elevation_m=st.elev[s], era5_elevation_m=elev[s],
                         height_m=h, n=int(ok.sum()), speed_00=sp[k, 0], speed_12=sp[k, 1], speed=sp[k, 2], density=balanced(r, t)[2],
                         yield_h=M_y[s, k], yield_speed_only_h=hpy * balanced(power(v), t)[2],
                         era5_speed=era["ws"][k], era5_density=era["rho"][k], era5_yield_h=hpy * era["cf"][k],
                         era5_speed_at_soundings=era["ws"][k] * step["ws"], era5_yield_at_soundings_h=E_y[s, k]))
    same.append(dict(station=name, n=o.size, measured=sp[i, 2], era5=era["ws"][i] * step["ws"], ratio=era["ws"][i] * step["ws"] / sp[i, 2],
                     r=np.corrcoef(o, e)[0, 1], sd_difference=(e - o).std(), measured_yield_h=M_y[s, i], era5_yield_h=E_y[s, i]))
    ratio.append(dict(station=name, months=int(use.sum()), factor_speed=step["ws"], factor_yield=step["cf"],
                      **{f"ratio_{h}m": era["ws"][k] * step["ws"] / sp[k, 2] for k, h in enumerate(H)},
                      **{f"yield_ratio_{h}m": E_y[s, k] / M_y[s, k] for k, h in enumerate(H)},
                      era5_500m_lowest_cell=E_cells[0, s].min(), era5_500m_highest_cell=E_cells[0, s].max(), measured_500m=sp[0, 2]))
    P = hpy * power(eqv(S_["v"][ok, :3], S_["r"][ok, :3]))
    yr = year(t)
    def yearly(a):
        c = [(yr == y) & (t % 24 == h) for y in cfg.years() for h in (0, 12)]
        return np.array([(a[c[2 * i]].mean(0) + a[c[2 * i + 1]].mean(0)) / 2 for i in range(len(c) // 2) if c[2 * i].sum() > 60 and c[2 * i + 1].sum() > 60])
    a, b = yearly(S_["v"][ok, :3]), yearly(P)
    B = np.random.default_rng(2026).integers(0, len(a), (5000, len(a)))
    line = dict(station=name, years=len(a))
    for q_, x in (("speed", a), ("yield", b)):
        for lab, (u, w) in (("500_minus_1000m", (0, 1)), ("1500_minus_1000m", (2, 1))):
            dif = x[:, u] - x[:, w]
            line[f"{q_}_{lab}"] = dif.mean()
            line[f"{q_}_{lab}_low"], line[f"{q_}_{lab}_high"] = np.quantile(dif[B].mean(1), (0.025, 0.975))
    minimum.append(line)
prof, fine = pd.DataFrame(rows), []
for s, S_ in enumerate(S):
    g = np.isfinite(S_["fine"][:, S_["z"] <= 3000]).all(1)                              # the same soundings at all heights
    for k in np.where(S_["z"] <= 3000)[0]:
        fine.append(dict(station=st.name[s], height_m=int(S_["z"][k]), n=int(g.sum()), **dict(zip(("speed_00", "speed_12", "speed"), balanced(S_["fine"][g, k], S_["t"][g])))))
pd.DataFrame(fine).to_csv(tab("radiosonde_profiles_fine"), index=False)
for name, r in (("radiosonde_profiles", rows), ("radiosonde_same_time", same), ("radiosonde_ratio", ratio), ("radiosonde_minimum", minimum)):
    d = pd.DataFrame(r)
    d.to_csv(tab(name), index=False)
    print(f"\n{name}\n" + (d[d.height_m <= 2000] if "height_m" in d else d).round(3).to_string(index=False))

# =========================================== the elasticity criterion on measured wind and density ==
curves = dict(cfg.curves(), low=dict(cut_in=3, rated=10, cut_out=25), low8=dict(cut_in=3, rated=8, cut_out=25))
err, plain, pen = [], [], []
for S_ in S:
    for k in range(H.size):
        ok = np.isfinite(S_["v"][:, k]) & np.isfinite(S_["r"][:, k])
        v, r, t = S_["v"][ok, k], S_["r"][ok, k], S_["t"][ok]
        rr = balanced(r, t)[2] / hc.RHO_STD
        for c in curves.values():
            on, nocut = v < c["cut_out"], dict(c, cut_out=1e9)
            mean = lambda x: balanced(np.where(on, x, 0.0), t)[2]
            y0 = mean(power(v, nocut))
            if y0 < 0.01:
                continue
            x = v * rr ** (1 / 6)
            cf, th, ta = mean(power(x, nocut)), mean(1.0 * (x >= c["rated"])), mean(1.0 * ((x >= c["cut_in"]) & (x < c["rated"])))
            eps = 1 - (th - ta / ((c["rated"] / c["cut_in"]) ** 3 - 1)) / cf
            exact = 1 - mean(power(eqv(v, r), nocut)) / y0
            err.append(exact - (1 - rr ** eps)); plain.append(exact - (1 - rr)); pen.append(exact)
rms = lambda x: 100 * np.sqrt(np.mean(np.square(x)))
crit = pd.DataFrame([dict(n=len(err), rmse_pp=rms(err), max_error_pp=100 * np.abs(err).max(), rmse_density_ratio_pp=rms(plain),
                          penalty_min_pct=100 * min(pen), penalty_max_pct=100 * max(pen))])
crit.to_csv(tab("radiosonde_criterion"), index=False)
print("\nradiosonde_criterion\n" + crit.round(2).to_string(index=False))

# ============================ the best three stations at one height, used at another height ==
rows = []
for lab, Y in (("measured", M_y), ("ERA5", E_y)):
    best = lambda k: np.argsort(-Y[:, k])[:3]
    for a in range(H.size):
        rows.append(dict(source=lab, chosen_at_m=H[a], stations=", ".join(st.name[k] for k in best(a)),
                         loss_at_500m_pct=100 * (1 - Y[best(a), 0].mean() / Y[best(0), 0].mean()),
                         spearman_with_500m=pd.Series(Y[:, a]).corr(pd.Series(Y[:, 0]), method="spearman")))
pd.DataFrame(rows).to_csv(tab("radiosonde_choice"), index=False)
print("\nradiosonde_choice\n" + pd.DataFrame(rows).round(2).to_string(index=False))

# ============================================== January 2024: the hours at 500 and at 1,000 m ==
files = hc.raw_files(cfg, 2024, 1)
if files:
    ds = xr.merge([hc.standardize(xr.open_dataset(f)) for f in files], compat="override", join="exact")
    if {"z", "u", "v", "t", "r"} <= set(ds.data_vars):
        a = {k: ds[k].values[:, :, J, I].astype(np.float64) for k in ("z", "u", "v", "t", "r")}      # time, level, station, cell
        out, _ = hc.interp_to_agl(a["z"], inv.zs.values[J, I], ds.level.values * 100.0, a["u"], a["v"], a["t"], a["r"], [500.0, 1000.0],
                                  cfg["analysis"]["extrap_limit_m"])
        v, hr = at(np.hypot(out["u"], out["v"])), ds.time.values.astype("datetime64[h]").astype(np.int64) % 24
        f = (v[hr == 0].mean(0) + v[hr == 12].mean(0)) / 2 / v.mean(0)
        jan = pd.DataFrame(dict(station=st.name, factor_500m=f[0], factor_1000m=f[1], difference=f[0] - f[1]))
        jan.to_csv(tab("radiosonde_hours_january"), index=False)
        print("\nradiosonde_hours_january\n" + jan.round(3).to_string(index=False))

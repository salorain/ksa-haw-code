"""Step 2. Reduce each month of raw ERA5 to compact statistics at heights above ground.

For every grid cell and target height the month is stored as running sums (sample
count, speed, speed squared, density, temperature, power density, normalized power
for every power curve with and without density correction) and a wind-speed
histogram. Any climatology, calendar-month or annual mean is then an exact sum of
these files, so the raw data can be deleted. Three-hourly u, v and density are kept
at series_heights_m for timing, calm-spell and portfolio analyses.

    python 02_extract.py 2024 1      # one month
    python 02_extract.py all         # every downloaded month not yet extracted
"""
import argparse

import numpy as np
import xarray as xr

import haw_core as hc

SERIES_ENC = {"u": (0.01, 0.0), "v": (0.01, 0.0), "rho": (2e-5, 0.9)}   # int16 scale, offset


def open_raw_month(cfg, y, m):
    files = hc.raw_files(cfg, y, m)
    if not files:
        raise FileNotFoundError(f"no raw files for {y}-{m:02d}")
    ds = xr.merge([hc.standardize(xr.open_dataset(f)) for f in files], compat="override", join="exact")
    missing = {"z", "t", "r", "u", "v"} - set(ds.data_vars)
    if missing:
        raise FileNotFoundError(f"{y}-{m:02d}: variables {sorted(missing)} not downloaded yet")
    return ds


def write_atomic(ds, path, encoding):
    """Write under a temporary name first, so that an interrupted run leaves no half-written month."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    ds.to_netcdf(tmp, encoding=encoding, engine="netcdf4", format="NETCDF4")
    tmp.replace(path)


def extract_month(cfg, y, m, inv):
    a = cfg["analysis"]
    heights = [float(h) for h in a["target_heights_m"]]
    s_heights = [float(h) for h in a["series_heights_m"]]
    all_h = sorted(set(heights) | set(s_heights))
    i_st = [all_h.index(h) for h in heights]
    i_se = [all_h.index(h) for h in s_heights]
    curves, ref = cfg.curves(), cfg.ref()
    bw = float(a["hist_bin_width"])
    nb = int(round(float(a["hist_max"]) / bw)) + 1                       # last bin open-ended

    ds = open_raw_month(cfg, y, m)
    zs = inv.zs.sel(latitude=ds.latitude, longitude=ds.longitude).values
    plev = ds.level.values.astype(np.float64) * 100.0
    nt, ny, nx = ds.sizes["time"], ds.sizes["latitude"], ds.sizes["longitude"]
    nh, shape = len(heights), (len(heights), ny, nx)
    acc = {k: np.zeros(shape) for k in ("s_ws", "s_ws2", "s_rho", "s_t", "s_wpd", "s_cf_rho_ref")}
    acc["n"] = np.zeros(shape, np.int64)
    acc["n_eff"] = np.zeros(shape, np.int64)
    s_cf = {c: np.zeros(shape) for c in curves}
    hist = np.zeros((nh, ny * nx * nb), np.int64)
    series = {k: [] for k in SERIES_ENC}
    diag = {"interpolated": 0, "extrapolated": 0, "missing": 0}

    for t0 in range(0, nt, 96):                                          # memory control
        sub = ds.isel(time=slice(t0, t0 + 96))
        out, dg = hc.interp_to_agl(sub.z.values, zs, plev, sub.u.values, sub.v.values,
                                   sub.t.values, sub.r.values, all_h, a["extrap_limit_m"])
        for k in diag:
            diag[k] += dg[k]
        rho_all = hc.air_density(out["p"], out["t"], out["rh"])
        if i_se:
            series["u"].append(out["u"][:, i_se])
            series["v"].append(out["v"][:, i_se])
            series["rho"].append(rho_all[:, i_se].astype(np.float32))
        u, v = out["u"][:, i_st].astype(np.float64), out["v"][:, i_st].astype(np.float64)
        T, rho = out["t"][:, i_st].astype(np.float64), rho_all[:, i_st]
        ws = np.hypot(u, v)
        ok = np.isfinite(ws) & np.isfinite(rho)
        z0 = lambda x: np.where(ok, x, 0.0).sum(0)
        acc["n"] += ok.sum(0)
        acc["n_eff"] += (ok & (ws >= ref["cut_in"]) & (ws < ref["cut_out"])).sum(0)
        acc["s_ws"] += z0(ws)
        acc["s_ws2"] += z0(ws ** 2)
        acc["s_rho"] += z0(rho)
        acc["s_t"] += z0(T)
        acc["s_wpd"] += z0(0.5 * rho * ws ** 3)
        for name, c in curves.items():
            s_cf[name] += z0(hc.normalized_power(ws, c["cut_in"], c["rated"], c["cut_out"]))
        acc["s_cf_rho_ref"] += z0(hc.normalized_power(hc.density_equivalent_speed(ws, rho),
                                                      ref["cut_in"], ref["rated"], ref["cut_out"]))
        ib = np.minimum(np.floor(np.where(ok, ws, 0.0) / bw), nb - 1).astype(np.int64)
        cell = np.arange(ny * nx).reshape(ny, nx)
        for k in range(nh):
            hist[k] += np.bincount((cell[None] * nb + ib[:, k])[ok[:, k]], minlength=ny * nx * nb)

    dims = ("height", "latitude", "longitude")
    cn = list(curves)
    st = xr.Dataset({k: (dims, v.astype(np.int32 if k.startswith("n") else np.float32)) for k, v in acc.items()},
                    coords={"height": heights, "latitude": ds.latitude.values,
                            "longitude": ds.longitude.values, "curve": cn,
                            "bin_lower": ("bin", np.arange(nb) * bw)})
    st["s_cf"] = (("curve",) + dims, np.stack([s_cf[c] for c in cn]).astype(np.float32))
    st["hist"] = (("height", "bin", "latitude", "longitude"),
                  hist.reshape(nh, ny, nx, nb).transpose(0, 3, 1, 2).astype(np.int16))
    st.attrs.update(year=y, month=m, n_times=int(nt), hist_bin_width=bw,
                    reference_curve=a["reference_curve"], source="ERA5 (C3S/ECMWF)",
                    **{f"n_{k}": v for k, v in diag.items()})

    if i_se:                                                             # series first: the statistics file marks
        sd = xr.Dataset({k: (("time", "height", "latitude", "longitude"), np.concatenate(series[k]))
                         for k in SERIES_ENC},
                        coords={"time": ds.time.values, "height": s_heights,
                                "latitude": ds.latitude.values, "longitude": ds.longitude.values})
        enc = {k: dict(scale_factor=s, add_offset=o, dtype="int16", _FillValue=-32768, zlib=True)
               for k, (s, o) in SERIES_ENC.items()}
        write_atomic(sd, cfg.series_file(y, m), enc)                     # the month as finished (steps 1 and 2 skip it)
    write_atomic(st, cfg.stats_file(y, m), {k: {"zlib": True, "complevel": 4} for k in st.data_vars})
    ds.close()
    if cfg["era5"].get("delete_raw_after_extraction", False):
        for f in hc.raw_files(cfg, y, m):
            f.unlink()
    tot = max(1, sum(diag.values()))
    print(f"{y}-{m:02d}: {nt} steps, extrapolated {100 * diag['extrapolated'] / tot:.3f}%, "
          f"missing {100 * diag['missing'] / tot:.3f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("year", help="year, or 'all'")
    ap.add_argument("month", nargs="?", type=int)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = hc.load_config(a.config)
    inv = hc.open_invariant(cfg)
    todo = cfg.months() if a.year == "all" else [(int(a.year), a.month)]
    for y, m in todo:
        if hc.raw_files(cfg, y, m) and not cfg.stats_file(y, m).exists():
            try:
                extract_month(cfg, y, m, inv)
            except FileNotFoundError as exc:                             # incomplete download
                print("skipped:", exc)

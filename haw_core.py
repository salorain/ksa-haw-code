"""Shared functions for the Saudi high-altitude wind assessment.

Physics (air density, power curve), interpolation from pressure levels to heights
above ground, geography (Kingdom mask, regions, distances), statistics (weighted
quantiles, Theil-Sen / Mann-Kendall, false-discovery rate, TOPSIS) and readers for
the monthly statistics and the 3-hourly series written by 02_extract.py.
"""
from __future__ import annotations

import calendar
import glob
import json
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

G = 9.80665          # m s-2, geopotential to height
RD = 287.058         # J kg-1 K-1, dry air
RV = 461.5           # J kg-1 K-1, water vapor
RHO_STD = 1.225      # kg m-3, standard density of power curves (IEC 61400-12-1)
R_EARTH_KM = 6371.0

LOAD_CENTERS = {     # approximate city-center coordinates (lat, lon)
    "Riyadh": (24.71, 46.68), "Jeddah": (21.49, 39.19), "Makkah": (21.39, 39.86),
    "Madinah": (24.47, 39.61), "Dammam": (26.43, 50.10), "Tabuk": (28.38, 36.57),
    "Abha": (18.22, 42.51), "Ha'il": (27.52, 41.69), "Buraydah": (26.33, 43.97),
    "Jazan": (16.89, 42.55), "Najran": (17.49, 44.13), "Sakaka": (29.97, 40.21),
    "Arar": (30.98, 41.04), "Al Bahah": (20.01, 41.47), "Hofuf": (25.38, 49.59),
    "Jubail": (27.00, 49.66), "Yanbu": (24.09, 38.06), "Taif": (21.27, 40.42),
}


# =============================================================== configuration ==
class Config(dict):
    def path(self, key):
        return Path(self["paths"][key])

    def months(self):
        y0, m0 = map(int, self["period"]["start"].split("-"))
        y1, m1 = map(int, self["period"]["end"].split("-"))
        return [(y, m) for y in range(y0, y1 + 1) for m in range(1, 13)
                if (y0, m0) <= (y, m) <= (y1, m1)]

    def tag(self):
        return f"{self['period']['start']}_{self['period']['end']}"

    def series_height(self):
        """Height (m) of the 3-hourly analyses: the first entry of series_heights_m."""
        return int(self["analysis"]["series_heights_m"][0])

    def years(self):
        return np.array(sorted({y for y, _ in self.months()}))

    def curves(self):
        return self["analysis"]["power_curves"]

    def ref(self):
        return self.curves()[self["analysis"]["reference_curve"]]

    def stats_file(self, y, m):
        return self.path("stats_dir") / f"{y:04d}" / f"stats_{y:04d}{m:02d}.nc"

    def series_file(self, y, m):
        return self.path("series_dir") / f"{y:04d}" / f"series_{y:04d}{m:02d}.nc"

    def raw_file(self, y, m, var):
        return self.path("raw_dir") / f"{y:04d}" / f"era5_pl_ksa_{y:04d}{m:02d}_{var}.nc"

    def out(self, *parts):
        p = self.path("out_dir").joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path="config.yaml") -> Config:
    with open(path) as f:
        return Config(yaml.safe_load(f))


def days_in_month(y, m):
    return [f"{d:02d}" for d in range(1, calendar.monthrange(y, m)[1] + 1)]


# ===================================================================== physics ==
def es_bolton(T):
    """Saturation vapor pressure (Pa) over water, Bolton (1980); T in K."""
    return 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


def air_density(p, T, rh_percent):
    """Moist-air density (kg m-3): rho = (p - e)/(Rd T) + e/(Rv T), e = rh * es(T).
    p in Pa, T in K, rh in percent (ERA5 convention, clipped to 0-100)."""
    e = np.clip(rh_percent, 0.0, 100.0) / 100.0 * es_bolton(T)
    e = np.minimum(e, 0.99 * p)
    return (p - e) / (RD * T) + e / (RV * T)


def normalized_power(ws, cut_in, rated, cut_out):
    """P/P_rated of the standardized airborne power curve: (v^3 - vin^3)/(vr^3 - vin^3)
    between cut-in and rated, 1 between rated and cut-out, 0 elsewhere."""
    ws = np.asarray(ws, dtype=np.float64)
    out = np.where((ws >= cut_in) & (ws < rated),
                   (ws ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3), 0.0)
    out = np.where((ws >= rated) & (ws < cut_out), 1.0, out)
    return np.where(np.isnan(ws), np.nan, out)


def density_equivalent_speed(ws, rho):
    """IEC 61400-12-1 density-equivalent speed v (rho / 1.225)^(1/3)."""
    return ws * np.cbrt(rho / RHO_STD)


def weibull_pdf(v, k, c):
    return (k / c) * (v / c) ** (k - 1) * np.exp(-(v / c) ** k)


def weibull_from_moments(mean, std):
    """Justus et al. (1978): k = (sigma/mu)^-1.086, c = mu / Gamma(1 + 1/k)."""
    from scipy.special import gamma
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (std / mean) ** -1.086
        return k, mean / gamma(1.0 + 1.0 / k)


# ============================================== pressure levels -> heights AGL ==
def _take(a, idx):
    return np.take_along_axis(a, idx[:, None], axis=1)[:, 0]


def interp_to_agl(z, zs, plev_pa, u, v, t, r, heights, extrap_limit_m=200.0):
    """Interpolate pressure-level fields to fixed heights above ground level (AGL).

    z, u, v, t, r: (time, level, lat, lon), levels ordered from high to low pressure;
    z is geopotential (m2 s-2), r relative humidity (%). zs: surface geopotential.
    AGL = (z - zs)/g. u, v, T and p are linear in height; RH is linear in ln(p).
    Levels below the terrain are never used. If the target lies below the lowest
    level above ground by no more than extrap_limit_m, the two lowest levels above
    ground are extrapolated; otherwise the value is NaN.
    Returns dict of (time, height, lat, lon) arrays and a dict of sample counts.
    """
    agl = (np.asarray(z, np.float64) - np.asarray(zs, np.float64)[None, None]) / G
    nt, nl, ny, nx = agl.shape
    pf = np.broadcast_to(np.asarray(plev_pa, np.float64)[None, :, None, None], agl.shape)
    lnp = np.log(pf)
    out = {k: np.full((nt, len(heights), ny, nx), np.nan, np.float32) for k in ("u", "v", "t", "rh", "p")}
    diag = {"interpolated": 0, "extrapolated": 0, "missing": 0}
    for ih, h in enumerate(heights):
        above = agl > h
        has_up = above.any(axis=1)
        iu = np.argmax(above, axis=1)                     # first level above the target
        il = iu - 1
        ilc = np.clip(il, 0, nl - 1)
        inter = has_up & (il >= 0) & (_take(agl, ilc) > 0.0)
        extra = (has_up & ~inter & (_take(agl, iu) > 0.0) & (iu + 1 < nl)
                 & ((_take(agl, iu) - h) <= extrap_limit_m))
        ok = inter | extra
        i0 = np.where(inter, ilc, iu)
        i1 = np.where(inter, iu, np.clip(iu + 1, 0, nl - 1))
        x0, x1 = _take(agl, i0), _take(agl, i1)
        with np.errstate(invalid="ignore", divide="ignore"):
            w = (h - x0) / (x1 - x0)
        for name, arr in (("u", u), ("v", v), ("t", t)):
            a0, a1 = _take(np.asarray(arr), i0), _take(np.asarray(arr), i1)
            out[name][:, ih] = np.where(ok, a0 + w * (a1 - a0), np.nan)
        p0, p1 = _take(pf, i0), _take(pf, i1)
        ph = p0 + w * (p1 - p0)
        out["p"][:, ih] = np.where(ok, ph, np.nan)
        r0, r1 = _take(np.asarray(r), i0), _take(np.asarray(r), i1)
        with np.errstate(invalid="ignore", divide="ignore"):
            wr = (np.log(ph) - _take(lnp, i0)) / (_take(lnp, i1) - _take(lnp, i0))
        out["rh"][:, ih] = np.where(ok, r0 + wr * (r1 - r0), np.nan)
        diag["interpolated"] += int(inter.sum())
        diag["extrapolated"] += int(extra.sum())
        diag["missing"] += int((~ok).sum())
    return out, diag


# =================================================================== ERA5 files ==
def standardize(ds):
    """Common layout: dims (time, level, latitude, longitude), level in hPa from
    high to low pressure, longitudes in -180..180."""
    ren = {"valid_time": "time", "pressure_level": "level", "isobaricInhPa": "level"}
    ds = ds.rename({k: v for k, v in ren.items() if k in ds.dims or k in ds.coords})
    ds = ds.drop_vars([d for d in ("number", "expver") if d in ds.coords or d in ds.data_vars])
    if "level" in ds.dims:
        ds = ds.sortby("level", ascending=False)
    return ds


def open_invariant(cfg):
    ds = standardize(xr.open_dataset(cfg.path("invariant_file")))
    if "time" in ds.dims:
        ds = ds.isel(time=0, drop=True)
    return ds.rename({"z": "zs"}).load()


# ================================================================== geography ==
def _shape(geom):
    from shapely.geometry import shape
    return shape(geom)


def ksa_polygon(cfg):
    from shapely.ops import unary_union
    gj = json.load(open(cfg.path("ksa_border")))
    return unary_union([_shape(f["geometry"]) for f in gj["features"] if f["properties"]["iso"] == "SAU"])


def ksa_regions(cfg):
    gj = json.load(open(cfg.path("ksa_regions")))
    return [(f["properties"]["name"], _shape(f["geometry"])) for f in gj["features"]]


def cell_fraction(lat, lon, poly, sub=10):
    """Fraction of each 0.25-degree cell inside a polygon (sub x sub sample points)."""
    from shapely import contains_xy
    off = (np.arange(sub) + 0.5) / sub - 0.5
    LA = lat[:, None, None, None] + off[None, None, :, None] * abs(lat[1] - lat[0])
    LO = lon[None, :, None, None] + off[None, None, None, :] * abs(lon[1] - lon[0])
    LA, LO = np.broadcast_arrays(LA, LO)
    return contains_xy(poly, LO.ravel(), LA.ravel()).reshape(LA.shape).mean(axis=(2, 3))


def cell_area_km2(lat, lon):
    a = R_EARTH_KM ** 2 * np.radians(abs(lat[1] - lat[0])) * np.radians(abs(lon[1] - lon[0])) \
        * np.cos(np.radians(lat))
    return np.repeat(a[:, None], len(lon), axis=1)


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def nearest_load_center(lat, lon):
    name, (a, o) = min(LOAD_CENTERS.items(), key=lambda kv: haversine_km(lat, lon, *kv[1]))
    return name, float(haversine_km(lat, lon, a, o))


class Grid:
    """Grid, Kingdom mask, area weights, eligibility, regions and terrain."""

    def __init__(self, cfg):
        from shapely import contains_xy
        from shapely.geometry import Point
        inv = open_invariant(cfg)
        self.lat, self.lon = inv.latitude.values, inv.longitude.values
        self.LON, self.LAT = np.meshgrid(self.lon, self.lat)
        self.frac = cell_fraction(self.lat, self.lon, ksa_polygon(cfg))
        self.area = cell_area_km2(self.lat, self.lon) * self.frac          # km2 inside the Kingdom
        self.w = self.area / self.area.sum()
        self.inside = self.frac > 0
        self.lsm, self.sdor = inv.lsm.values, inv.sdor.values
        self.elev = inv.zs.values / G
        lf = cfg["screening"]["min_land_fraction"]
        self.eligible = (self.frac >= lf) & (self.lsm >= lf)
        regs = ksa_regions(cfg)
        self.region_names = [n for n, _ in regs]
        reg = np.full(self.LAT.shape, "", dtype=object)
        for name, geom in regs:                                          # cell center inside a region
            reg[contains_xy(geom, self.LON, self.LAT) & (reg == "")] = name
        for j, i in zip(*np.where(reg == "")):                           # else the nearest region
            pt = Point(self.LON[j, i], self.LAT[j, i])
            reg[j, i] = min(regs, key=lambda r: 0.0 if r[1].contains(pt) else r[1].distance(pt))[0]
        self.region = reg

    def kmean(self, field):
        """Area-weighted mean over the Kingdom (last two axes are lat, lon)."""
        return np.nansum(np.asarray(field, np.float64) * self.w, axis=(-2, -1))

    def kquant(self, field, q):
        return wquantile(np.asarray(field)[self.inside], self.w[self.inside], q)


# ================================================================= statistics ==
def wquantile(x, w, q):
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x)
    o = np.argsort(x[ok])
    xs, ws = x[ok][o], w[ok][o]
    return np.interp(q, (np.cumsum(ws) - 0.5 * ws) / ws.sum(), xs)


def theil_sen_mk(y, x):
    """Theil-Sen slope and two-sided Mann-Kendall p-value along axis 0 (tie-corrected)."""
    from scipy.stats import norm
    y = np.asarray(y, np.float64)
    n = y.shape[0]
    i, j = np.triu_indices(n, 1)
    dy = y[j] - y[i]
    dx = (x[j] - x[i]).reshape((-1,) + (1,) * (y.ndim - 1))
    slope = np.median(dy / dx, axis=0)
    s = np.sign(dy).sum(axis=0)
    flat = y.reshape(n, -1)
    var = np.full(flat.shape[1], n * (n - 1) * (2 * n + 5) / 18.0)
    for c in np.where((np.diff(np.sort(flat, axis=0), axis=0) == 0).any(axis=0))[0]:
        _, cnt = np.unique(flat[:, c], return_counts=True)
        var[c] -= (cnt * (cnt - 1) * (2 * cnt + 5)).sum() / 18.0
    var = var.reshape(s.shape)
    z = np.where(s > 0, (s - 1) / np.sqrt(var), np.where(s < 0, (s + 1) / np.sqrt(var), 0.0))
    return slope, 2.0 * norm.sf(np.abs(z))


def tfpw_mk(y, x):
    """Mann-Kendall test after trend-free pre-whitening (Yue et al., 2002)."""
    slope, _ = theil_sen_mk(y, x)
    xr_ = x.reshape((-1,) + (1,) * (y.ndim - 1))
    det = y - slope * xr_
    d0 = det - det.mean(axis=0)
    r1 = (d0[1:] * d0[:-1]).sum(axis=0) / (d0 ** 2).sum(axis=0)
    _, p = theil_sen_mk(det[1:] - r1 * det[:-1] + slope * xr_[1:], x[1:])
    return p, r1


def fdr_bh(p, alpha=0.05):
    """Benjamini-Hochberg false-discovery-rate control: mask of significant tests."""
    p = np.asarray(p, float)
    ps = np.sort(p[np.isfinite(p)])
    below = ps <= alpha * np.arange(1, ps.size + 1) / ps.size
    thr = ps[np.where(below)[0].max()] if below.any() else 0.0
    return np.isfinite(p) & (p <= thr)


def run_lengths(mask):
    """Lengths of consecutive True runs in a 1-D boolean array."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def corr_matrix(a):
    """Pearson correlation between the columns of a (time, n)."""
    a = a - a.mean(0)
    a = a / np.sqrt((a ** 2).sum(0))
    return a.T @ a


def topsis(X, w, sign):
    """TOPSIS closeness to the ideal solution. X (n, m); w (m,) or (k, m)."""
    R = X / np.sqrt((X ** 2).sum(0))
    best = np.where(sign > 0, R.max(0), R.min(0))
    worst = np.where(sign > 0, R.min(0), R.max(0))
    w = np.atleast_2d(w)
    dp = np.sqrt((((R - best) ** 2)[None] * (w ** 2)[:, None, :]).sum(-1))
    dm = np.sqrt((((R - worst) ** 2)[None] * (w ** 2)[:, None, :]).sum(-1))
    c = dm / (dp + dm)
    return c[0] if c.shape[0] == 1 else c


def thin_by_distance(order, lat, lon, n, spacing_km):
    """Walk down a ranked list and keep entries at least spacing_km from those kept."""
    keep = []
    for i in order:
        if all(haversine_km(lat[i], lon[i], lat[j], lon[j]) >= spacing_km for j in keep):
            keep.append(int(i))
        if len(keep) == n:
            break
    return keep


def solar_elevation_deg(times, lat, lon):
    """Solar elevation (deg) for UTC times x points (Spencer 1971 declination and
    equation of time); about 0.3 deg accuracy, enough for a day/night split."""
    t = np.asarray(times).astype("datetime64[s]")
    doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(int) + 1
    hr = (t - t.astype("datetime64[D]")).astype(int) / 3600.0
    g = 2 * np.pi * (doy - 1 + (hr - 12) / 24) / 365.0
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    la = np.radians(np.asarray(lat, float))
    ha = np.radians((hr[:, None] * 60 + eot[:, None] + 4 * np.asarray(lon, float)[None]) / 4.0 - 180.0)
    s = np.sin(la)[None] * np.sin(dec)[:, None] + np.cos(la)[None] * np.cos(dec)[:, None] * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(s, -1, 1)))


# ======================================================= readers of our outputs ==
def load_monthly_cube(cfg):
    """Monthly fields at all heights from the monthly statistics, cached as .npz:
    cf (speed only), cf_rho (density-corrected), ws, wpd, rho, avail (fraction of time
    with cut-in <= v < cut-out), with nsteps, year and month per file."""
    mm = cfg.months()
    ref = cfg["analysis"]["reference_curve"]
    cache = cfg.path("cache_dir") / f"monthly_cube_{cfg.tag()}_{ref}.npz"      # one cache per period and curve
    if cache.exists():
        return dict(np.load(cache))
    keys = ("cf", "cf_rho", "ws", "wpd", "rho", "avail")
    cube, nsteps = {k: [] for k in keys}, []
    for y, m in mm:
        with xr.open_dataset(cfg.stats_file(y, m)) as d:
            inv = 1.0 / d["n"].values.astype(np.float64)
            cube["cf"].append(d["s_cf"].sel(curve=ref).values * inv)
            cube["cf_rho"].append(d["s_cf_rho_ref"].values * inv)
            cube["ws"].append(d["s_ws"].values * inv)
            cube["wpd"].append(d["s_wpd"].values * inv)
            cube["rho"].append(d["s_rho"].values * inv)
            cube["avail"].append(d["n_eff"].values * inv)
            nsteps.append(d.attrs["n_times"])
    out = {k: np.stack(v).astype(np.float32) for k, v in cube.items()}
    out.update(year=np.array([y for y, _ in mm]), month=np.array([m for _, m in mm]),
               nsteps=np.array(nsteps))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def sum_monthly(cfg, names):
    """Sum selected variables of the monthly statistics over the whole period."""
    acc = None
    for y, m in cfg.months():
        with xr.open_dataset(cfg.stats_file(y, m)) as d:
            if acc is None:
                acc = {k: d[k].values.astype(np.float64) for k in names}
                coords = {k: d[k].values for k in ("height", "curve", "bin_lower") if k in d.coords}
            else:
                for k in names:
                    acc[k] += d[k].values
    return acc, coords


def wavg(x, ns, sel=None):
    """Sample-weighted mean over months (axis 0)."""
    sel = slice(None) if sel is None else sel
    w = ns[sel].astype(np.float64)
    return np.tensordot(w / w.sum(), x[sel].astype(np.float64), axes=(0, 0))


def annual(x, cube, years):
    return np.stack([wavg(x, cube["nsteps"], cube["year"] == y) for y in years])


def monthly(x, cube):
    return np.stack([wavg(x, cube["nsteps"], cube["month"] == m) for m in range(1, 13)])


class Series:
    """3-hourly wind speed and density at the first series height for cells inside the
    Kingdom, cached once as memory-mapped arrays (uint16) under cache_dir."""

    def __init__(self, cfg, grid):
        cd = cfg.path("cache_dir")
        cd.mkdir(parents=True, exist_ok=True)
        self.cells = np.where(grid.inside.ravel())[0]                     # flat (lat, lon) index
        f = {k: cd / f"series_{k}_{cfg.series_height()}m_{cfg.tag()}.npy" for k in ("ws", "rho", "time")}
        if not f["time"].exists():                                        # one cache per height and period
            self._build(cfg, f)
        self.ws_raw = np.load(f["ws"], mmap_mode="r")
        self.rho_raw = np.load(f["rho"], mmap_mode="r")
        self.time = np.load(f["time"]).astype("datetime64[s]")
        self.lat, self.lon = grid.LAT.ravel()[self.cells], grid.LON.ravel()[self.cells]
        self.ref = cfg.ref()

    def _build(self, cfg, out):
        files = [cfg.series_file(y, m) for y, m in cfg.months()]
        sizes = [xr.open_dataset(f).sizes["time"] for f in files]
        nt, nc = int(sum(sizes)), self.cells.size
        ws = np.lib.format.open_memmap(out["ws"], "w+", np.uint16, (nt, nc))
        rho = np.lib.format.open_memmap(out["rho"], "w+", np.uint16, (nt, nc))
        tt = np.empty(nt, "datetime64[s]")
        o = 0
        for f, n in zip(files, sizes):
            with xr.open_dataset(f) as d:
                u, v, r = (d[k].sel(height=cfg.series_height()).values.reshape(n, -1)[:, self.cells]
                           for k in ("u", "v", "rho"))
                ws[o:o + n] = np.round(np.hypot(u, v) * 100).astype(np.uint16)
                rho[o:o + n] = np.round(r * 2e4).astype(np.uint16)
                tt[o:o + n] = d["time"].values.astype("datetime64[s]")
            o += n
        ws.flush(), rho.flush()
        np.save(out["time"], tt.astype(np.int64))

    def col(self, flat_index):
        return int(np.where(self.cells == flat_index)[0][0])

    def cf(self, cols=slice(None), corrected=True):
        ws = self.ws_raw[:, cols].astype(np.float32) * 0.01
        if corrected:
            ws = ws * np.cbrt(self.rho_raw[:, cols].astype(np.float32) * (5e-5 / RHO_STD))
        r = self.ref
        return normalized_power(ws, r["cut_in"], r["rated"], r["cut_out"]).astype(np.float32)


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=2, default=conv))


def raw_files(cfg, y, m):
    return sorted(Path(p) for p in glob.glob(str(cfg.raw_file(y, m, "*"))))

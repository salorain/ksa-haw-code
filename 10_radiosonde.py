#!/usr/bin/env python3
"""Step 10. Measured wind profiles of the Saudi radiosonde stations, 2005-2024.

Downloads the period-of-record files of the Saudi stations of the Integrated Global Radiosonde
Archive, version 2 (IGRA; NOAA National Centers for Environmental Information; Durre et al., 2006)
and interpolates every sounding launched at 00 or 12 UTC to fixed heights above the station.
Nothing is taken from ERA5 here.

Method
  - Geopotential height is reported at the standard levels only for many soundings. Levels that
    carry wind and pressure but no height are placed by interpolating height linearly in ln(p).
  - Wind speed (not its components) is interpolated linearly in height between the two nearest wind
    levels. All soundings are used, because a limit on the distance between the levels could favor
    certain weather conditions and bias the mean.
  - Test of the interpolation: each standard pressure level (925, 850, 700 hPa) more than 300 m above
    the station is left out in turn and interpolated from its neighbors.
  - Air density follows from pressure, temperature and humidity (Bolton, 1980), as in haw_core.py.

Output in <out>/: stations.csv, one soundings_<id>.npz per station, summary.csv, interpolation_test.csv
    speed (m/s), density (kg/m3) and gap (m) by sounding and height; time (hours since 1970-01-01)

    python 10_radiosonde.py [--out outputs/radiosonde] [--raw data/igra] [--no-download]
"""
import argparse
import csv
import datetime as dt
import math
import multiprocessing as mp
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

BASES = ("https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive",
         "https://www.ncei.noaa.gov/pub/data/igra")
LIST = ("doc/igra2-station-list.txt", "igra2-station-list.txt")
DATA = ("access/data-por/{}-data.txt.zip", "data/data-por/{}-data.txt.zip")
Y0, Y1 = 2005, 2024
HEIGHTS = np.array([100, 200, 300, 400, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000], float)
STANDARD = (92500.0, 85000.0, 70000.0)                      # Pa, for the test of the interpolation
RD, RV = 287.058, 461.5
NAN = float("nan")


def fetch(rel, path):
    """Download with curl; the second address is tried when the first fails."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    for base, r in zip(BASES, rel):
        cmd = ["curl", "-fL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30",
               "-sS", "-o", str(part), f"{base}/{r}"]
        if subprocess.call(cmd) == 0 and part.stat().st_size > 0:
            part.rename(path)
            return path
    raise SystemExit(f"could not download {rel[0]}. Please check the internet connection.")


def station_list(path):
    out = []
    for ln in open(path, encoding="ascii", errors="replace"):
        if ln.startswith("SAM") and len(ln) > 80:
            s = dict(id=ln[0:11], lat=float(ln[12:20]), lon=float(ln[21:30]), elev=float(ln[31:37]),
                     name=ln[41:71].strip(), first=int(ln[72:76]), last=int(ln[77:81]), nobs=int(ln[82:88]))
            if s["last"] >= Y0 and s["first"] <= Y1:
                out.append(s)
    return out


def num(b, scale=1.0):
    try:
        v = int(b)
    except ValueError:
        return NAN
    return NAN if v in (-9999, -8888) else v * scale


def soundings(path):
    """Yield (datetime of the header, hour, levels) for all soundings between Y0 and Y1.
    Columns of levels: surface flag, p (Pa), z (m), T (K), RH (0-1), dew-point depression (K),
    wind direction (deg), wind speed (m/s). Fixed columns as in igra2-data-format.txt."""
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        for ln in f:
            if ln[:1] != b"#":
                continue
            year, n = int(ln[13:17]), int(ln[32:36])
            if not (Y0 - 1 <= year <= Y1):
                for _ in range(n):
                    next(f)
                continue
            head = (year, int(ln[18:20]), int(ln[21:23]), int(ln[24:26]), ln[27:31])
            lev = np.empty((n, 8))
            for i in range(n):
                d = next(f)
                lev[i] = (1.0 if d[1:2] == b"1" else 0.0, num(d[9:15]), num(d[16:21]), num(d[22:27], .1) + 273.15,
                          num(d[28:33], .001), num(d[34:39], .1), num(d[40:45]), num(d[46:51], .1))
            yield head, lev


def nominal_time(head):
    """Nominal launch time (hours since 1970) and hour, 00 or 12 UTC; None for other hours."""
    y, m, d, h, rel = head
    if h == 99:
        try:
            h = int(rel[:2])
        except ValueError:
            return None
        if h == 99:
            return None
    day = (dt.date(y, m, d) - dt.date(1970, 1, 1)).days
    if h == 23:
        return (day + 1) * 24, 0
    if h in (0, 1):
        return day * 24, 0
    if h in (11, 12, 13):
        return day * 24 + 12, 12
    return None


def es(t):
    """Saturation vapor pressure (Pa) after Bolton (1980)."""
    return 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))


def bracket(h, targets):
    """Index of the level above each target, or -1 when the target lies outside the levels."""
    k = np.searchsorted(h, targets, side="left")
    k[(k == 0) & (h[0] == targets)] = 1
    return np.where((k == 0) | (k >= h.size), -1, k)


def unique_sorted(h, *cols, tol=0.5):
    """Sort by h and drop entries that lie within tol of the previous one."""
    o = np.argsort(h, kind="stable")
    h = h[o]
    keep = np.r_[True, np.diff(h) > tol]
    return (h[keep],) + tuple(c[o][keep] for c in cols)


def profile(lev, elev):
    """Wind speed, density and level gap at HEIGHTS, number of wind levels and the test of the
    interpolation at the standard levels (reported, interpolated), or None when no wind can be used."""
    sfc, p, z, t, rh, dd, wd, ws = lev.T
    z = z.copy()
    is_sfc = sfc == 1
    z0 = z[is_sfc][0] if is_sfc.any() and np.isfinite(z[is_sfc][0]) else elev
    z[is_sfc] = z0
    ok = np.isfinite(p) & np.isfinite(z) & (p > 0)
    if ok.sum() >= 2:                                        # heights of levels that report pressure only
        x, zz = unique_sorted(-np.log(p[ok]), z[ok], tol=1e-5)
        up = np.r_[True, np.diff(zz) > 0]
        x, zz = x[up], zz[up]
        miss = np.isfinite(p) & ~np.isfinite(z) & (p > 0)
        if miss.any() and x.size >= 2:
            xm = -np.log(p[miss])
            zi = np.interp(xm, x, zz)
            zi[(xm < x[0]) | (xm > x[-1])] = NAN
            z[miss] = zi
    h = z - z0
    w = np.isfinite(h) & np.isfinite(ws) & (ws >= 0) & (ws < 120) & (h >= 0) & (h < 12000)
    if w.sum() < 2:
        return None
    hw, sw, pw = unique_sorted(np.where(is_sfc, 10.0, h)[w], ws[w], p[w])         # surface wind is measured at 10 m
    if hw.size < 2:
        return None
    k = bracket(hw, HEIGHTS)
    speed, gap = np.full(HEIGHTS.size, NAN), np.full(HEIGHTS.size, NAN)
    g = k > 0
    j = k[g]
    speed[g] = sw[j - 1] + (HEIGHTS[g] - hw[j - 1]) / (hw[j] - hw[j - 1]) * (sw[j] - sw[j - 1])
    gap[g] = hw[j] - hw[j - 1]
    test = np.full((len(STANDARD), 2), NAN)
    for i, ps in enumerate(STANDARD):
        q = np.where(np.isfinite(pw) & (np.abs(pw - ps) < 10) & (hw > 300))[0]
        if q.size:
            o = np.abs(hw - hw[q[0]]) > 5
            if o.any() and hw[o][0] < hw[q[0]] < hw[o][-1]:
                test[i] = sw[q[0]], np.interp(hw[q[0]], hw[o], sw[o])
    rho = np.full(HEIGHTS.size, NAN)
    m = np.isfinite(h) & np.isfinite(t) & np.isfinite(p) & (p > 0) & (h >= 0) & (t > 180) & (t < 340)
    if m.sum() >= 2:
        e = np.where(np.isfinite(dd), es(t - np.where(np.isfinite(dd), dd, 0.0)),
                     np.where(np.isfinite(rh), rh * es(t), 0.0))
        ht, tt, lp, ee = unique_sorted(h[m], t[m], np.log(p[m]), e[m])
        if ht.size >= 2:
            inside = (HEIGHTS >= ht[0]) & (HEIGHTS <= ht[-1])
            T, P, E = np.interp(HEIGHTS, ht, tt), np.exp(np.interp(HEIGHTS, ht, lp)), np.interp(HEIGHTS, ht, ee)
            rho[inside] = ((P - E) / (RD * T) + E / (RV * T))[inside]
    return speed, rho, gap, int(w.sum()), test


def run_station(job):
    s, raw, out = job
    best, other, seen = {}, 0, 0
    for head, lev in soundings(Path(raw) / f"{s['id']}-data.txt.zip"):
        seen += 1
        try:
            t = nominal_time(head)
        except ValueError:
            t = None
        if t is None:
            other += 1
            continue
        year = (dt.datetime(1970, 1, 1) + dt.timedelta(hours=t[0])).year
        if not (Y0 <= year <= Y1):
            continue
        r = profile(lev, s["elev"])
        if r is not None and (t[0] not in best or r[3] > best[t[0]][3]):
            best[t[0]] = r
    times = np.array(sorted(best), dtype=np.int64)
    if times.size:
        sp = np.array([best[t][0] for t in times]); rh = np.array([best[t][1] for t in times])
        gp = np.array([best[t][2] for t in times]); nl = np.array([best[t][3] for t in times])
        q = lambda a, c: np.where(np.isfinite(a), np.round(a * c), -1).astype(np.int16)
        np.savez_compressed(Path(out) / f"soundings_{s['id']}.npz", time=times, height=HEIGHTS, speed=q(sp, 100),
                            density=q(rh, 10000), gap=q(np.minimum(gp, 30000), 1), levels=nl.astype(np.int16),
                            test=np.array([best[t][4] for t in times], np.float32),
                            scale=np.array([100, 10000, 1]), lat=s["lat"], lon=s["lon"], elev=s["elev"], name=s["name"])
    return s, times.size, seen, other


def summary(out, stations):
    """Mean of the 00 and 12 UTC means by station and height, and the test of the interpolation."""
    rows, tests = [], []
    for s in stations:
        f = Path(out) / f"soundings_{s['id']}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        sp, hr = np.where(d["speed"] >= 0, d["speed"] / 100.0, np.nan), d["time"] % 24
        for k, h in enumerate(d["height"]):
            m = [sp[hr == x, k] for x in (0, 12)]
            n = [int(np.isfinite(x).sum()) for x in m]
            mean = [float(np.nanmean(x)) if c >= 100 else NAN for x, c in zip(m, n)]
            rows.append(dict(id=s["id"], name=s["name"], height_m=int(h), n_00=n[0], n_12=n[1],
                             speed_00=round(mean[0], 2), speed_12=round(mean[1], 2), speed_mean=round(sum(mean) / 2, 2)))
        for i, p in enumerate(STANDARD):
            for x in (0, 12):
                t = d["test"][hr == x, i]
                t = t[np.isfinite(t).all(1)]
                if len(t) >= 100:
                    tests.append(dict(id=s["id"], name=s["name"], level_hpa=int(p / 100), hour=x, n=len(t),
                                      reported=round(float(t[:, 0].mean()), 2), interpolated=round(float(t[:, 1].mean()), 2),
                                      difference=round(float((t[:, 1] - t[:, 0]).mean()), 2)))
    for name, r in (("summary", rows), ("interpolation_test", tests)):
        with open(Path(out) / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/radiosonde")
    ap.add_argument("--raw", default="data/igra")
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lst = raw / "igra2-station-list.txt"
    if not a.no_download:
        fetch(LIST, lst)
    st = station_list(lst)
    if not st:
        raise SystemExit("no Saudi station found in the station list")
    print(f"{len(st)} Saudi stations with data between {Y0} and {Y1}")
    for i, s in enumerate(st, 1):
        p = raw / f"{s['id']}-data.txt.zip"
        if not a.no_download:
            fetch(tuple(d.format(s["id"]) for d in DATA), p)
        print(f"  [{i}/{len(st)}] {s['id']} {s['name']:<28} {p.stat().st_size / 1e6:6.1f} MB", flush=True)
    print("reading the soundings ...", flush=True)
    with mp.Pool(min(4, mp.cpu_count())) as pool:
        done = []
        for s, n, seen, other in pool.imap_unordered(run_station, [(s, str(raw), str(out)) for s in st]):
            print(f"  {s['id']} {s['name']:<28} {n:6d} soundings used of {seen} ({other} at other hours)", flush=True)
            done.append(dict(s, used=n, read=seen, other_hours=other))
    done.sort(key=lambda d: d["id"])
    with open(out / "stations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(done[0])); w.writeheader(); w.writerows(done)
    rows = summary(out, done)
    hs = [500, 1000, 1500, 2000, 3000]
    print("\nmean measured wind speed (m/s), average of 00 and 12 UTC\n" + " " * 30 + "".join(f"{h:>8d}" for h in hs))
    for s in done:
        v = {r["height_m"]: r["speed_mean"] for r in rows if r["id"] == s["id"]}
        if v:
            print(f"{s['name'][:28]:<30}" + "".join(f"{v[h]:8.2f}" if not math.isnan(v[h]) else "       -" for h in hs))
    (out / "DONE.txt").write_text(dt.datetime.now().isoformat())
    print(f"\nfinished: results are in {out.resolve()}")


if __name__ == "__main__":
    sys.exit(main())

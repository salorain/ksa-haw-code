"""Step 5. Spatial complementarity, multi-criteria ranking of sites and portfolios.

Run after 04_timing_reliability.py (it reads the night-share, direction and
calm-spell fields written there).

Outputs in outputs/tables: correlation_vs_distance_<h>m, regional_correlation_<h>m,
regional_correlation_daily_<h>m, ranked_cells_multicriteria, candidates_multicriteria,
portfolio_statistics_<h>m, portfolio_duration_curves_<h>m, portfolio_members_<h>m;
outputs/headline_complementarity.json and headline_ranking.json.

    python 05_complementarity_ranking.py
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

import haw_core as hc

cfg = hc.load_config()
grid = hc.Grid(cfg)
cube = hc.load_monthly_cube(cfg)
S = hc.Series(cfg, grid)
ns, hpy, years = cube["nsteps"], cfg["analysis"]["hours_per_year"], cfg.years()
H = np.array(cfg["analysis"]["target_heights_m"])
hs = int(cfg["analysis"]["series_heights_m"][0])
rk = cfg["ranking"]
step_h = 24.0 / len(cfg["era5"]["hours"])
nper = len(cfg["era5"]["hours"])
tab = lambda name: cfg.out("tables", f"{name}.csv")


def anomaly(cf, tm, hour=True):
    """Remove the calendar-month (x hour-of-day) mean from each column."""
    mon = tm.astype("datetime64[M]").astype(int) % 12
    hr = ((tm - tm.astype("datetime64[D]")).astype(int) // 3600) if hour else np.zeros(tm.size, int)
    key = mon * 24 + hr
    out = np.empty_like(cf)
    for k in np.unique(key):
        s = key == k
        out[s] = cf[s] - cf[s].mean(0)
    return out


# ============================================ correlation against distance (Fig. 10a) ==
elig = grid.eligible.ravel()[S.cells]
jj, ii = np.unravel_index(S.cells, grid.LAT.shape)
pick = np.where(elig & (jj % 2 == 0) & (ii % 2 == 0))[0]           # every second cell
cf = S.cf(pick)
nd = cf.shape[0] // nper
day = S.time[::nper][:nd]
daily = cf[:nd * nper].reshape(nd, nper, -1).mean(1)
mats = {"3-hourly": hc.corr_matrix(cf.astype(np.float64)),
        "3-hourly, seasonal and diurnal cycle removed": hc.corr_matrix(anomaly(cf, S.time).astype(np.float64)),
        "daily mean": hc.corr_matrix(daily.astype(np.float64)),
        "daily mean, seasonal cycle removed": hc.corr_matrix(anomaly(daily, day, hour=False).astype(np.float64))}
iu = np.triu_indices(pick.size, 1)
dvec = hc.haversine_km(S.lat[pick][:, None], S.lon[pick][:, None], S.lat[pick][None], S.lon[pick][None])[iu]
rows, summ = [], {}
for name, m in mats.items():
    r = m[iu]
    med = []
    for b0 in range(0, 2000, 100):
        s = (dvec >= b0) & (dvec < b0 + 100)
        if s.sum() < 30:
            continue
        q = np.quantile(r[s], [0.1, 0.25, 0.5, 0.75, 0.9])
        rows.append(dict(series=name, d_lo_km=b0, d_hi_km=b0 + 100, d_mid_km=b0 + 50, n_pairs=int(s.sum()),
                         r_p10=q[0], r_p25=q[1], r_median=q[2], r_p75=q[3], r_p90=q[4]))
        med.append((b0 + 50, q[2]))
    med = np.array(med)
    (L, c), _ = curve_fit(lambda d, L, c: (1 - c) * np.exp(-d / L) + c, dvec, r, p0=(400.0, 0.0))
    summ[name] = dict(efolding_length_km=L, asymptote=c,
                      distance_r_half_km=float(np.interp(0.5, med[::-1, 1], med[::-1, 0])),
                      median_r_beyond_1000km=float(np.median(r[dvec > 1000])),
                      share_pairs_negative_pct=100 * float((r < 0).mean()))
pd.DataFrame(rows).to_csv(tab(f"correlation_vs_distance_{hs}m"), index=False)

# ---- regional mean series and their correlation ------------------------------------------
reg_of = grid.region.ravel()[S.cells]
a_of = grid.area.ravel()[S.cells]
rs = np.zeros((S.time.size, len(grid.region_names)))
ksum = np.zeros(S.time.size)
for c0 in range(0, S.cells.size, 400):
    cols = np.arange(c0, min(S.cells.size, c0 + 400))
    blk = S.cf(cols).astype(np.float64)
    ksum += blk @ a_of[cols]
    for k, n in enumerate(grid.region_names):
        s = reg_of[cols] == n
        rs[:, k] += blk[:, s] @ a_of[cols][s]
rs /= np.array([a_of[reg_of == n].sum() for n in grid.region_names])
kser = ksum / a_of.sum()                                            # uniform build-out
names = grid.region_names
pd.DataFrame(hc.corr_matrix(anomaly(rs, S.time)), index=names, columns=names).to_csv(tab(f"regional_correlation_{hs}m"))
rd = rs[:nd * nper].reshape(nd, nper, -1).mean(1)
pd.DataFrame(hc.corr_matrix(anomaly(rd, day, hour=False)), index=names, columns=names).to_csv(
    tab(f"regional_correlation_daily_{hs}m"))
summ["kingdom_aggregate"] = dict(mean_cf=kser.mean(), cov_3h=kser.std() / kser.mean(),
                                 frac_below_5pct_rated=(kser < 0.05).mean())
summ["n_cells_sampled"] = int(pick.size)
hc.save_json(cfg.out("headline_complementarity.json"), summ)

# ================================================ multi-criteria ranking (TOPSIS) ==
cap = cfg["screening"]["operating_ceilings_m"][0]                  # reachable by present systems
flh_c = hc.wavg(cube["cf_rho"], ns) * hpy
flh_n = hc.wavg(cube["cf"], ns) * hpy
avail = hc.wavg(cube["avail"], ns)
ann = hc.annual(cube["cf_rho"], cube, years) * hpy
cov = ann.std(0, ddof=1) / ann.mean(0)
p90 = np.quantile(ann, 0.10, axis=0)
mc = hc.monthly(cube["cf_rho"], cube)
mw = np.array([ns[cube["month"] == m].sum() for m in range(1, 13)], float)
E = mc * mw[:, None, None, None]
summer = E[[m - 1 for m in cfg["screening"]["summer_months"]]].sum(0) / E.sum(0)
k = int((H <= cap).sum())
b = np.nanargmax(flh_c[:k], axis=0)                                # better layer at or below the ceiling
take = lambda f: np.take_along_axis(f[:k], b[None], axis=0)[0]
idx = np.where((grid.eligible & np.isfinite(take(flh_c))).ravel())[0]
lat, lon = grid.LAT.ravel()[idx], grid.LON.ravel()[idx]
nl = [hc.nearest_load_center(a, o) for a, o in zip(lat, lon)]
df = pd.DataFrame({"lat": lat, "lon": lon, "region": grid.region.ravel()[idx],
                   "layer_m": H[b.ravel()[idx]], "yield_flh": take(flh_c).ravel()[idx],
                   "flh_nominal": take(flh_n).ravel()[idx], "availability": take(avail).ravel()[idx],
                   "summer_share": take(summer).ravel()[idx], "interannual_cov": take(cov).ravel()[idx],
                   "p90_flh": take(p90).ravel()[idx], "terrain_sdor": grid.sdor.ravel()[idx],
                   "elevation_m": grid.elev.ravel()[idx], "nearest_load_center": [x[0] for x in nl],
                   "dist_load_km": [x[1] for x in nl]})
for h in (500, 1000, 3000, 5000):
    df[f"flh_corr_{h}m"] = flh_c[list(H).index(h)].ravel()[idx]
crit = list(rk["criteria"])
sign = np.array([rk["criteria"][c][0] for c in crit], float)
w0 = np.array([rk["criteria"][c][1] for c in crit], float)
X = df[crit].to_numpy(float)
df["topsis"] = hc.topsis(X, w0, sign)
df["rank"] = df.topsis.rank(ascending=False, method="min").astype(int)
df["rank_yield_only"] = df.yield_flh.rank(ascending=False, method="min").astype(int)
P = (X - X.min(0)) / (X.max(0) - X.min(0)) + 1e-12                 # entropy weights (alternative)
P /= P.sum(0)
ent = -(P * np.log(P)).sum(0) / np.log(len(P))
w_ent = (1 - ent) / (1 - ent).sum()
df["topsis_entropy_weights"] = hc.topsis(X, w_ent, sign)

# weight uncertainty: Dirichlet around the baseline ("informed") and uniform simplex ("agnostic")
rng = np.random.default_rng(rk["seed"])
top = max(1, int(round(0.05 * len(df))))
for label, alpha in (("informed", rk["dirichlet_concentration"] * w0), ("agnostic", np.ones(len(w0)))):
    W = rng.dirichlet(alpha, rk["n_weight_draws"])
    ranks = np.empty((len(W), len(df)), np.int32)
    for c0 in range(0, len(W), 250):
        ranks[c0:c0 + 250] = (-hc.topsis(X, W[c0:c0 + 250], sign)).argsort(1).argsort(1) + 1
    df[f"rank_p05_{label}"] = np.quantile(ranks, 0.05, axis=0)
    df[f"rank_median_{label}"] = np.median(ranks, axis=0)
    df[f"rank_p95_{label}"] = np.quantile(ranks, 0.95, axis=0)
    df[f"p_top5pct_{label}"] = (ranks <= top).mean(0)

# descriptors at the series height (not used in the score)
dz = np.load(cfg.path("cache_dir") / "diurnal.npz")
relf = xr.open_dataset(cfg.out("fields", "reliability.nc"))
dirs = np.array(["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])
df[f"night_energy_share_{hs}m"] = dz["night_energy_share"].ravel()[idx]
df[f"p95_lull_h_{hs}m"] = relf.p95_lull_h.values.ravel()[idx]
df[f"zero_output_frac_{hs}m"] = relf.zero_frac.values.ravel()[idx]
df[f"prevailing_energy_dir_{hs}m"] = dirs[np.nanargmax(np.nan_to_num(dz["dir_energy"], nan=-1), axis=0).ravel()[idx]]
df["flat_index"] = idx
df = df.sort_values("topsis", ascending=False).reset_index(drop=True)
df.to_csv(tab("ranked_cells_multicriteria"), index=False)

chosen = hc.thin_by_distance(df.index.to_numpy(), df.lat.to_numpy(), df.lon.to_numpy(),
                             rk["n_candidates"], rk["min_spacing_km"])
cand = df.loc[chosen].reset_index(drop=True)
tiers = sum(([f"Tier {t}"] * n for t, n in enumerate(rk["tiers"], start=1)), [])
cand.insert(0, "tier", (tiers + ["Reserve"] * len(cand))[:len(cand)])
cand.insert(1, "site", [f"S{i + 1:02d}" for i in range(len(cand))])
cand.to_csv(tab("candidates_multicriteria"), index=False)

# ================================================= portfolios at the series height ==
f_s = flh_c[list(H).index(hs)].ravel()
la, lo = grid.LAT.ravel(), grid.LON.ravel()
inS = set(S.cells.tolist())
pool_all = np.array([i for i in idx if i in inS])
order = pool_all[np.argsort(-f_s[pool_all])]
n_p, sp = rk["portfolio_size"], rk["min_spacing_km"]
top_yield = hc.thin_by_distance(order, la, lo, n_p, sp)
pool = order[: int(0.2 * len(order))]                              # best 20% of cells by yield
cols = np.array([S.col(i) for i in pool])
srt = np.argsort(cols)
cf_pool = S.cf(cols[srt])[:, np.argsort(srt)]
sel, tot = [0], cf_pool[:, 0].astype(np.float64).copy()
while len(sel) < n_p:                                              # greedy: minimize aggregate CoV
    okj = np.array([j not in sel and all(hc.haversine_km(la[pool[j]], lo[pool[j]], la[pool[q]], lo[pool[q]]) >= sp
                                         for q in sel) for j in range(len(pool))])
    cs = tot[:, None] + cf_pool[:, okj]
    j = int(np.where(okj)[0][np.argmin(cs.std(0) / cs.mean(0))])
    sel.append(j)
    tot += cf_pool[:, j]
sets = {"best single site": [int(order[0])], f"top {n_p} by yield": top_yield,
        f"{n_p} sites chosen for low aggregate variability": [int(pool[j]) for j in sel],
        f"{len(cand)} multi-criteria candidates": cand.flat_index.astype(int).tolist()}


def portfolio_stats(p):
    low = p < 0.05
    rl = hc.run_lengths(low) * step_h
    return dict(mean_cf=p.mean(), cov=p.std() / p.mean(), zero_output_pct=100 * (p <= 0).mean(),
                below_5pct_rated_pct=100 * low.mean(), p05_cf=np.quantile(p, 0.05),
                p50_cf=np.quantile(p, 0.5), p95_cf=np.quantile(p, 0.95),
                longest_spell_below_5pct_d=rl.max() / 24.0 if rl.size else 0.0)


prow, dur, members = [], {}, []
qs = np.linspace(0, 1, 201)
for name, cells in sets.items():
    c = np.sort([S.col(i) for i in cells])
    cfm = S.cf(c).astype(np.float64)
    st = portfolio_stats(cfm.mean(1))
    if len(cells) > 1:
        st["mean_pairwise_r"] = hc.corr_matrix(cfm.copy())[np.triu_indices(len(cells), 1)].mean()
    st["mean_site_flh"] = f_s[cells].mean()
    prow.append(dict(portfolio=name, n_sites=len(cells), **st))
    dur[name] = np.quantile(cfm.mean(1), 1 - qs)
    members += [dict(portfolio=name, lat=la[i], lon=lo[i], region=grid.region.ravel()[i], flh_corrected=f_s[i])
                for i in cells]
prow.append(dict(portfolio="uniform build-out over the Kingdom", n_sites=int(S.cells.size),
                 **portfolio_stats(kser), mean_site_flh=kser.mean() * hpy))
dur["uniform build-out over the Kingdom"] = np.quantile(kser, 1 - qs)
pd.DataFrame(prow).to_csv(tab(f"portfolio_statistics_{hs}m"), index=False)
dd = pd.DataFrame(dur)
dd.insert(0, "exceedance_pct", 100 * qs)
dd.to_csv(tab(f"portfolio_duration_curves_{hs}m"), index=False)
pd.DataFrame(members).to_csv(tab(f"portfolio_members_{hs}m"), index=False)
hc.save_json(cfg.out("headline_ranking.json"), dict(
    n_cells_ranked=len(df), entropy_weights=dict(zip(crit, w_ent)),
    spearman_baseline_vs_entropy=spearmanr(df.topsis, df.topsis_entropy_weights).correlation,
    spearman_baseline_vs_yield_only=spearmanr(df.topsis, df.yield_flh).correlation,
    top5pct_size=top, candidates=cand.to_dict(orient="records"), portfolios=prow))
print(cand[["tier", "site", "lat", "lon", "region", "layer_m", "yield_flh", "p_top5pct_informed"]].round(3).to_string(index=False))
print(pd.DataFrame(prow)[["portfolio", "mean_cf", "below_5pct_rated_pct", "longest_spell_below_5pct_d"]].round(3).to_string(index=False))

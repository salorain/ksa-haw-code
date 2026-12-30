"""Step 7. Cost of screening at a fixed height, density penalty, and cut-out convention.

Run after 03_vertical.py (it uses the monthly cube built there; sections B and D also
read the wind-speed histograms of the monthly statistics, about one minute).

Outputs in outputs/tables:
  screening_agreement          agreement of the yield map at each height with the 500 m map
  screening_sites              mean yield at 500 m and 1,000 m of the 19 best sites chosen on each map
  screening_site_members       location of these sites
  screening_robustness         overlap and yield loss for other shares, site numbers, spacings, periods
  density_penalty              yield penalty, density deficit and energy produced at rated power by height
  density_penalty_by_region    the same comparison for the 13 regions at the three lowest heights
  density_penalty_500m         penalty at 500 m by percentile and by terrain elevation
  cutout_convention            corrected yield with cut-out on the density-equivalent speed (reference),
                               on the true wind speed, and on the dynamic pressure

    python 07_screening_height.py
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr

import haw_core as hc

cfg = hc.load_config()
grid = hc.Grid(cfg)
cube = hc.load_monthly_cube(cfg)
ns, hpy, years = cube["nsteps"], cfg["analysis"]["hours_per_year"], cfg.years()
H = np.array(cfg["analysis"]["target_heights_m"])
i5, i10 = list(H).index(500), list(H).index(1000)
rk, ref = cfg["ranking"], cfg.ref()
N_SITES, SPACING = rk["n_candidates"], rk["min_spacing_km"]
SHARES = (5, 10, 20)                                       # best x % of the eligible cells
tab = lambda name: cfg.out("tables", f"{name}.csv")

flh_n = hc.wavg(cube["cf"], ns) * hpy                      # speed only
flh_c = hc.wavg(cube["cf_rho"], ns) * hpy                  # density-corrected
rho = hc.wavg(cube["rho"], ns)
cells = np.where(grid.eligible.ravel())[0]                 # candidates: eligible cells only
la, lo, reg = grid.LAT.ravel(), grid.LON.ravel(), grid.region.ravel()
flat = lambda f: np.asarray(f, float).reshape(-1)


def best_cells(field, n):
    """The n eligible cells with the highest value of a (lat, lon) field, best first."""
    f = flat(field)[cells]
    return cells[np.argsort(-f, kind="stable")[:n]]


def overlap(a, b, pct):
    """Common cells (%) of the best pct % of the eligible cells on two maps."""
    n = int(round(pct / 100 * cells.size))
    return 100 * np.intersect1d(best_cells(a, n), best_cells(b, n)).size / n


def best_sites(field, n=N_SITES, spacing=SPACING):
    """Best sites by the value of a map alone, at least `spacing` km apart."""
    return np.array(hc.thin_by_distance(best_cells(field, cells.size), la, lo, n, spacing))


def loss(chosen_on, delivered, n=N_SITES, spacing=SPACING):
    """Yield lost (%) by sites chosen on one map relative to sites chosen on the delivered map."""
    d = flat(delivered)
    return 100 * (1 - d[best_sites(chosen_on, n, spacing)].mean() / d[best_sites(delivered, n, spacing)].mean())


# ================================================ A. screening at a fixed height ==
rows = []
for i, h in enumerate(H):
    if h != 500:
        r = spearmanr(flat(flh_c[i5])[cells], flat(flh_c[i])[cells]).correlation
        rows.append(dict(height_m=h, spearman_r=r, **{f"overlap_best{p}pct": overlap(flh_c[i5], flh_c[i], p) for p in SHARES}))
agree = pd.DataFrame(rows)
agree.to_csv(tab("screening_agreement"), index=False)

maps = {"corrected 500 m": flh_c[i5], "corrected 1000 m": flh_c[i10],
        "speed-only 1000 m": flh_n[i10], "speed-only 500 m": flh_n[i5]}
ref_sites = best_sites(flh_c[i5])
rows, members = [], []
for name, f in maps.items():
    s = best_sites(f)
    near = [min(hc.haversine_km(la[k], lo[k], la[q], lo[q]) for q in ref_sites) <= SPACING for k in s]
    count = pd.Series(reg[s]).value_counts()
    rows.append(dict(chosen_on=name, n_sites=s.size, flh_500m=flat(flh_c[i5])[s].mean(),
                     flh_1000m=flat(flh_c[i10])[s].mean(), loss_at_500m_pct=loss(f, flh_c[i5]),
                     within_spacing_of_500m_choice=int(np.sum(near)),
                     regions=", ".join(f"{k} {v}" for k, v in count.items())))
    members += [dict(chosen_on=name, rank=j + 1, lat=la[k], lon=lo[k], region=reg[k],
                     flh_500m=flat(flh_c[i5])[k], flh_1000m=flat(flh_c[i10])[k]) for j, k in enumerate(s)]
sites = pd.DataFrame(rows)
sites.to_csv(tab("screening_sites"), index=False)
pd.DataFrame(members).to_csv(tab("screening_site_members"), index=False)
share_500 = 100 * grid.w[flh_c[i5] > flh_c[i10]].sum()     # Kingdom area where 500 m beats 1,000 m

# ---- robustness: share of cells, number and spacing of sites, period -------------------------
rob = [dict(test="share of cells", case=f"best {p} %", overlap_pct=overlap(flh_c[i5], flh_c[i10], p))
       for p in (1, 2, 5, 10, 20, 30)]
for n in (5, 10, 19, 30, 50):
    for km in (0, 50, 75, 100, 150):
        rob.append(dict(test="sites x spacing", case=f"{n} sites, {km} km",
                        loss_corrected_map_pct=loss(flh_c[i10], flh_c[i5], n, km),
                        loss_speed_only_map_pct=loss(flh_n[i10], flh_c[i5], n, km)))
ann_c, ann_n = hc.annual(cube["cf_rho"], cube, years) * hpy, hc.annual(cube["cf"], cube, years) * hpy
half = {f"{years[0]}-{years[9]}": slice(0, 10), f"{years[10]}-{years[-1]}": slice(10, 20)}
hc_, hn_ = ({k: a[s].mean(0) for k, s in half.items()} for a in (ann_c, ann_n))
for k in half:
    c, n1 = hc_[k], hn_[k]
    rob.append(dict(test="half-period", case=k, overlap_pct=overlap(c[i5], c[i10], 5),
                    loss_corrected_map_pct=loss(c[i10], c[i5]), loss_speed_only_map_pct=loss(n1[i10], c[i5])))
a, b = hc_.values()                                        # agreement of a height with itself, as a benchmark
for i, h in ((i5, 500), (i10, 1000)):
    rob.append(dict(test="benchmark", case=f"{h} m, first against second half", overlap_pct=overlap(a[i], b[i], 5)))
yr = np.array([[overlap(ann_c[y, i5], ann_c[y, i10], 5), loss(ann_c[y, i10], ann_c[y, i5]),
                loss(ann_n[y, i10], ann_c[y, i5])] for y in range(len(years))])
for name, q in (("minimum", np.min), ("median", np.median), ("maximum", np.max)):
    o, l1, l2 = q(yr, axis=0)
    rob.append(dict(test="single years", case=name, overlap_pct=o, loss_corrected_map_pct=l1, loss_speed_only_map_pct=l2))
no_aqaba = np.where((grid.LAT > 27.5) & (grid.LON < 35.2), 0.0, 1.0)      # narrow channel, not resolved by ERA5
rob.append(dict(test="without the Gulf of Aqaba", case="19 sites, 75 km",
                loss_corrected_map_pct=loss(flh_c[i10] * no_aqaba, flh_c[i5] * no_aqaba),
                loss_speed_only_map_pct=loss(flh_n[i10] * no_aqaba, flh_c[i5] * no_aqaba)))
pd.DataFrame(rob).to_csv(tab("screening_robustness"), index=False)

# =============== B and D need the histograms: one pass over the monthly statistics ==
# e_rated: time at rated power in the speed-only yield (15-30 m/s are bin edges, so it is exact);
# n30: time with v >= 30 m/s (exact); n_eq, n_dyn: time with v (rho/rho0)^(1/3) or ^(1/2) >= 30 m/s,
# from the histogram with the monthly mean density and speeds spread evenly within each 0.5 m/s bin.
shape = flh_c.shape
e_rated, n30, n_eq, n_dyn = (np.zeros(shape) for _ in range(4))
bw, nsub = cfg["analysis"]["hist_bin_width"], 10
for y, m in cfg.months():
    with xr.open_dataset(cfg.stats_file(y, m)) as d:
        hist = d["hist"].values.astype(np.float64)         # (height, bin, lat, lon)
        q = d["s_rho"].values / d["n"].values / hc.RHO_STD
        low = d["bin_lower"].values
    e_rated += hist[:, (low >= ref["rated"]) & (low < ref["cut_out"])].sum(1)
    fast = np.where(low >= ref["cut_out"])[0]
    n30 += hist[:, fast].sum(1)
    for j in fast:
        for s in (np.arange(nsub) + 0.5) / nsub:
            v = low[j] + s * bw
            n_eq += hist[:, j] / nsub * (v * np.cbrt(q) >= ref["cut_out"])
            n_dyn += hist[:, j] / nsub * (v * np.sqrt(q) >= ref["cut_out"])
e_rated, n30, n_eq, n_dyn = (x / ns.sum() * hpy for x in (e_rated, n30, n_eq, n_dyn))      # hours per year

# ====================================== B. density penalty against density deficit ==
kn, kc, kr = grid.kmean(flh_n), grid.kmean(flh_c), grid.kmean(rho)
pen, dfc = 100 * (1 - kc / kn), 100 * (1 - kr / hc.RHO_STD)
dens = pd.DataFrame(dict(height_m=H, penalty_pct=pen, density_deficit_pct=dfc, ratio=pen / dfc,
                         speed_only_energy_at_rated_pct=100 * grid.kmean(e_rated) / kn,
                         error_of_simple_scaling_pct=100 * (grid.kmean(flh_n * rho / hc.RHO_STD) / kc - 1)))
dens.to_csv(tab("density_penalty"), index=False)
rows = []
for name in grid.region_names:
    s = (grid.region == name) & grid.inside
    w = grid.area[s] / grid.area[s].sum()
    for i in range(3):
        p, d = 100 * (1 - (flh_c[i][s] @ w) / (flh_n[i][s] @ w)), 100 * (1 - (rho[i][s] @ w) / hc.RHO_STD)
        rows.append(dict(region=name, height_m=H[i], penalty_pct=p, density_deficit_pct=d, ratio=p / d))
pd.DataFrame(rows).to_csv(tab("density_penalty_by_region"), index=False)

# ============================================ C. penalty at 500 m within the Kingdom ==
cell_pen = 100 * (1 - flh_c[i5] / flh_n[i5])
rows = [dict(group=f"area percentile {int(100 * p)}", penalty_pct=float(grid.kquant(cell_pen, p))) for p in (0.05, 0.5, 0.95)]
for z0, z1 in ((-np.inf, 200), (200, 500), (500, 800), (800, 1200), (1200, np.inf)):
    s = grid.inside & (grid.elev >= z0) & (grid.elev < z1)
    rows.append(dict(group=f"terrain {z0} to {z1} m", area_pct=100 * grid.w[s].sum(),
                     penalty_pct=100 * (1 - (flh_c[i5][s] @ grid.w[s]) / (flh_n[i5][s] @ grid.w[s]))))
rows.append(dict(group="Spearman r, speed-only against corrected map",
                 value=spearmanr(flat(flh_n[i5])[cells], flat(flh_c[i5])[cells]).correlation))
rows += [dict(group=f"overlap of the best {p} %, speed-only against corrected map", value=overlap(flh_n[i5], flh_c[i5], p))
         for p in (5, 10)]
pd.DataFrame(rows).to_csv(tab("density_penalty_500m"), index=False)

# ============================================================= D. cut-out convention ==
# Samples with v >= 30 m/s and equivalent speed < 30 m/s count as rated in the reference yield.
true_co = flh_c - np.clip(n30 - n_eq, 0, None)
dyn_co = flh_c + np.clip(n_eq - n_dyn, 0, None)
rows = []
for i, h in enumerate(H):
    row = dict(height_m=h, true_cut_out_speed_ms=ref["cut_out"] / np.cbrt(kr[i] / hc.RHO_STD))
    for name, f in (("equivalent", flh_c), ("true", true_co), ("dynamic", dyn_co)):
        k = grid.kmean(f[i])
        row.update({f"flh_{name}": k, f"change_{name}_pct": 100 * (k / kc[i] - 1), f"penalty_{name}_pct": 100 * (1 - k / kn[i]),
                    f"area_ge3000_{name}_pct": 100 * grid.w[f[i] >= 3000].sum(),
                    f"area_ge4000_{name}_pct": 100 * grid.w[f[i] >= 4000].sum()})
    rows.append(row)
cut = pd.DataFrame(rows).drop(columns="change_equivalent_pct")
cut.to_csv(tab("cutout_convention"), index=False)

hc.save_json(cfg.out("headline_screening_height.json"), dict(
    n_eligible=int(cells.size), pct_area_500m_above_1000m=share_500, agreement=agree.to_dict(orient="records"),
    sites=sites.to_dict(orient="records"), density=dens.to_dict(orient="records"), cutout=cut.to_dict(orient="records")))
print(agree.round(3).to_string(index=False))
print(sites.round(1).to_string(index=False))
print(dens.round(2).to_string(index=False))
print(cut[["height_m", "flh_equivalent", "flh_true", "flh_dynamic", "change_true_pct", "change_dynamic_pct"]].round(1).to_string(index=False))
print(f"500 m yield above 1,000 m yield over {share_500:.1f} % of the Kingdom")

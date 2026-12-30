"""Step 9. What each choice of a screening costs, and when a density ratio is enough.

Run after 03_vertical.py (and after 05_complementarity_ranking.py for the TOPSIS check of the sites).
One pass over the monthly statistics (about one minute) builds a cache of wind-speed histograms by
calendar month; everything else takes about one minute.

Outputs in outputs/tables:
  height_pairs             yield lost when sites are chosen at one height and operated at another,
                           shared best cells, rank correlation, and the share expected from it
  rated_speed_family       500 m against 1,000 m for rated speeds of 8 to 18 m/s
  screening_choices        yield lost at 500 m through the height, the device, the density, the period
                           and the quantity used for the ranking
  reanalysis_error_tests   the same losses and overlaps when the ERA5 wind at 500 m is wrong: everywhere by the
                           same factor, at random, or on the western plateau only
  density_criterion        elasticity criterion against the full calculation, by power curve; also with
                           Weibull distributions from mean and standard deviation, and a plain density ratio
  density_criterion_national  the same for the national means, by height
  density_elasticity_bins  elasticity against mean speed / rated speed, with Weibull curves
  power_curve_shape        the criterion and the main losses for an output that rises linearly, with the square
                           of the wind speed, or first with the cube and then in a straight line
  sites_500m, areas_500m   the 19 highest-yield sites at 500 m and the range of their values by area

    python 09_general_criteria.py
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import gamma, gammainc
from scipy.stats import multivariate_normal, norm, spearmanr

import haw_core as hc

cfg = hc.load_config()
grid = hc.Grid(cfg)
cube = hc.load_monthly_cube(cfg)
ns, hpy, years = cube["nsteps"], cfg["analysis"]["hours_per_year"], cfg.years()
H = np.array(cfg["analysis"]["target_heights_m"])
i5, i10 = list(H).index(500), list(H).index(1000)
rk, ref = cfg["ranking"], cfg.ref()
N_SITES, SPACING, SPACINGS = rk["n_candidates"], rk["min_spacing_km"], (0, 50, 75, 100, 150)
tab = lambda name: cfg.out("tables", f"{name}.csv")

inside = np.where(grid.inside.ravel())[0]                  # all cells with a part inside the country
pick_ = lambda f: np.asarray(f, float).reshape(np.shape(f)[:-2] + (-1,))[..., inside]
la, lo, w = pick_(grid.LAT), pick_(grid.LON), pick_(grid.w)
el = np.where(grid.eligible.ravel()[inside])[0]            # eligible cells, as positions in `inside`
nat = lambda a: (np.asarray(a) * w).sum(-1) / w.sum()      # national mean

# ======================================================= histograms by calendar month ==
cache = cfg.path("cache_dir") / f"month_histograms_{cfg.tag()}.npz"
if not cache.exists():
    hist = np.zeros((12, H.size, int(cfg["analysis"]["hist_max"] / cfg["analysis"]["hist_bin_width"]) + 1, inside.size), np.float32)
    srho, sn = np.zeros((12, H.size, inside.size)), np.zeros((12, H.size, inside.size))
    for y, m in cfg.months():
        with xr.open_dataset(cfg.stats_file(y, m)) as d:
            hist[m - 1] += d["hist"].values.reshape(H.size, hist.shape[2], -1)[:, :, inside]
            srho[m - 1] += d["s_rho"].values.reshape(H.size, -1)[:, inside]
            sn[m - 1] += d["n"].values.reshape(H.size, -1)[:, inside]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, hist=hist, rho=srho / sn)
with np.load(cache) as z:
    hist, rho_m = z["hist"], z["rho"]                      # month x height x bin x cell, month x height x cell
H_all, n_all = hist.sum(0), hist.sum((0, 2))
bw, NSUB = cfg["analysis"]["hist_bin_width"], 5            # each bin is represented by five evenly spaced speeds
V = np.arange(hist.shape[2])[:, None] * bw + (np.arange(NSUB) + 0.5) * bw / NSUB
V3 = V ** 3
ratio = (rho_m * hist.sum(2)).sum(0) / n_all / hc.RHO_STD  # mean density / standard density
v_mean = np.einsum("b,hbc->hc", V.mean(1), H_all) / n_all
power = lambda v, c: hc.normalized_power(v, **c)


def corrected(curve, heights=range(H.size), speed_factor=1.0, true_cut_out=False, n=3):
    """Density-corrected yield (h per year) from the histograms; speed_factor scales the wind speed.
    Between cut-in and rated speed the output rises with the nth power of the wind speed."""
    a, b, c = curve["cut_in"] ** n, curve["rated"] ** n, curve["cut_out"] ** 3
    f3, out = speed_factor ** 3, []
    for h in heights:
        cf = np.zeros(inside.size)
        for m in range(12):
            g = f3 * rho_m[m, h] / hc.RHO_STD               # cube of the factor on the wind speed
            for s in range(NSUB):
                x = V3[:, s][:, None] * g                  # cube of the density-equivalent speed
                on = V3[:, s][:, None] * f3 < c if true_cut_out else x < c
                cf += (np.clip((x ** (n / 3) - a) / (b - a), 0, 1) * on * hist[m, h]).sum(0) / NSUB
        out.append(cf / n_all[h] * hpy)
    return np.array(out)


def order(f):
    return el[np.argsort(-f[el], kind="stable")]


def overlap(a, b, share=0.05):
    n = int(round(share * el.size))
    return 100 * np.intersect1d(order(a)[:n], order(b)[:n]).size / n


def best_sites(f, km=SPACING):
    return np.array(hc.thin_by_distance(order(f), la, lo, N_SITES, km))


def loss(chosen_on, delivered, km=SPACING):
    """Yield lost (%) by the best sites of one map relative to the best sites of the delivered map."""
    return 100 * (1 - delivered[best_sites(chosen_on, km)].mean() / delivered[best_sites(delivered, km)].mean())


def loss_range(chosen_on, delivered):
    x = [loss(chosen_on, delivered, km) for km in SPACINGS]
    return dict(loss_pct=loss(chosen_on, delivered), loss_min_pct=min(x), loss_max_pct=max(x),
                overlap_best5pct=overlap(chosen_on, delivered))


yc = pick_(hc.wavg(cube["cf_rho"], ns)) * hpy              # exact three-hourly yields of the reference curve
yn = pick_(hc.wavg(cube["cf"], ns)) * hpy
wpd, ws = pick_(hc.wavg(cube["wpd"], ns)), pick_(hc.wavg(cube["ws"], ns))
ann = pick_(hc.annual(cube["cf_rho"][:, i5], cube, years)) * hpy

# ============================================================== A. every pair of heights ==
def expected_overlap(rs, share=0.05):
    """Shared best cells (%) of two jointly normal maps with Spearman coefficient rs."""
    r, z = 2 * np.sin(np.pi * rs / 6), norm.ppf(1 - share)
    return 100 * (1 - 2 * norm.cdf(z) + multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([z, z])) / share


rows = []
for a, ha in enumerate(H):
    for b, hb in enumerate(H):
        if a != b:
            rs = spearmanr(yc[a][el], yc[b][el])[0]
            rows.append(dict(chosen_at_m=ha, operated_at_m=hb, **loss_range(yc[a], yc[b]), spearman=rs,
                             overlap_expected_pct=expected_overlap(rs)))
pairs = pd.DataFrame(rows)
pairs.to_csv(tab("height_pairs"), index=False)
print(pairs.pivot(index="chosen_at_m", columns="operated_at_m", values="loss_pct").round(1).to_string())

# =================================================================== B. rated speed ==
def area_of(k):
    """The three areas of the best sites at 500 m."""
    if lo[k] < 36.5:
        return "gulf_of_aqaba"
    if lo[k] > 46:
        return "northern_gulf_coast"
    return "western_plateau" if 40 < lo[k] < 45.5 and 19 < la[k] < 26 else "elsewhere"


AREAS = ("western_plateau", "northern_gulf_coast", "gulf_of_aqaba", "elsewhere")
fam, rows = {}, []
for vr in np.arange(8, 19):
    c = dict(cut_in=ref["cut_in"], rated=float(vr), cut_out=ref["cut_out"])
    fam[vr] = corrected(c)
    y, y0 = fam[vr], np.einsum("b,hbc->hc", power(V, c).mean(1), H_all) / n_all * hpy
    found = [area_of(k) for k in best_sites(y[i5])]
    up = [loss(y[a], y[b]) for a in range(4, H.size) for b in range(4, H.size) if a != b]
    rows.append(dict(rated_ms=vr, yield_500m=nat(y[i5]), yield_1000m=nat(y[i10]), cf_500m_pct=100 * nat(y[i5]) / hpy,
                     height_of_minimum_m=H[nat(y).argmin()], **loss_range(y[i10], y[i5]),
                     max_loss_between_2500_and_5000m_pct=max(up), penalty_500m_pct=100 * (1 - nat(y[i5]) / nat(y0[i5])),
                     penalty_1500m_pct=100 * (1 - nat(y[2]) / nat(y0[2])),
                     area_minimum_1000_1500m_pct=100 * w[np.isin(y.argmin(0), (1, 2))].sum() / w.sum(),
                     **{f"sites_{a}": found.count(a) for a in AREAS}))
fam_t = pd.DataFrame(rows)
fam_t.to_csv(tab("rated_speed_family"), index=False)
print(fam_t.round(1).to_string(index=False))

# ============================================ C. what each choice costs at 500 m ==
half = [ann[:10].mean(0), ann[10:].mean(0)]
rows = [dict(choice="height", case=f"{H[a]} m", **loss_range(yc[a], yc[i5])) for a in range(1, H.size)]
rows += [dict(choice="density ignored", case="speed-only yield at 500 m", **loss_range(yn[i5], yc[i5])),
         dict(choice="other decade", case="chosen 2005-2014, operated 2015-2024", **loss_range(half[0], half[1])),
         dict(choice="other decade", case="chosen 2015-2024, operated 2005-2014", **loss_range(half[1], half[0])),
         dict(choice="quantity", case="mean wind speed at 500 m", **loss_range(ws[i5], yc[i5])),
         dict(choice="quantity", case="wind power density at 500 m", **loss_range(wpd[i5], yc[i5]))]
rows += [dict(choice="device", case=f"chosen for 15 m/s, operated at {vr} m/s", **loss_range(yc[i5], fam[vr][i5])) for vr in fam]
rows += [dict(choice="device, reversed", case=f"chosen for {vr} m/s, operated at 15 m/s", **loss_range(fam[vr][i5], yc[i5])) for vr in fam]
rows += [dict(choice="1,000 m and another device", case=f"chosen for 15 m/s, operated at {vr} m/s", **loss_range(yc[i10], fam[vr][i5])) for vr in fam]
both = yc[i5] + yc[i10]
rows += [dict(choice="mean of 500 and 1,000 m", case=f"operated at {H[k]} m", **loss_range(both, yc[k])) for k in (i5, i10)]
one = [loss(a, yc[i5]) for a in ann]
rows += [dict(choice="single year", case=q, loss_pct=f(one)) for q, f in (("minimum", np.min), ("median", np.median), ("maximum", np.max))]
choices = pd.DataFrame(rows)
choices.to_csv(tab("screening_choices"), index=False)
print(choices.round(1).to_string(index=False))

# ====================================================== D. if the ERA5 wind is wrong ==
rows = []
for f in (0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15):        # the same relative error everywhere at 500 m
    y = corrected(ref, [i5], f)[0]
    rows.append(dict(test="uniform bias of the 500 m wind", case=f"{100 * (f - 1):+.0f} %", yield_500m=nat(y),
                     area_500m_above_1000m_pct=100 * w[y > yc[i10]].sum() / w.sum(), **loss_range(yc[i10], y)))
a, b = 0.8, 1.0                                            # bias at which the national yields are equal
for _ in range(30):
    c = (a + b) / 2
    a, b = (c, b) if nat(corrected(ref, [i5], c)[0]) < nat(yc[i10]) else (a, c)
rows.append(dict(test="uniform bias that equals the yields at 500 and 1,000 m", case=f"{100 * (c - 1):+.1f} %"))
dist, rng = hc.haversine_km(la[:, None], lo[:, None], la[None], lo[None]), np.random.default_rng(2026)
y500 = corrected(ref, [i5])[0]
for length in (100, 300):                                  # local errors with an exponential correlation in space
    chol = np.linalg.cholesky(np.exp(-dist / length) + 1e-6 * np.eye(la.size))
    for sd in (0.03, 0.05, 0.10):                          # compare with radiosonde_ratio.csv (step 11)
        draw = [corrected(ref, [i5], 1 + sd * (chol @ rng.standard_normal(la.size)))[0] for _ in range(100)]
        L, O = np.array([loss(y, y500) for y in draw]), np.array([overlap(y, y500) for y in draw])
        rows.append(dict(test=f"random local errors, length {length} km", case=f"{100 * sd:.0f} %", loss_pct=L.mean(),
                         loss_min_pct=np.quantile(L, 0.05), loss_max_pct=np.quantile(L, 0.95), overlap_best5pct=O.mean()))
plateau, el_all = (la < 25.5) & (lo > 40) & (lo < 45.5), el                 # western plateau, where no radiosonde station exists
for f in (0.95, 0.90, 0.86):                               # factor on the wind at 500 m; compare with radiosonde_ratio.csv (step 11)
    y = corrected(ref, [i5], np.where(plateau, f, 1.0))[0]
    rows.append(dict(test="wind at 500 m over the western plateau", case=f"{100 * (f - 1):+.0f} %", yield_500m=nat(y),
                     sites_on_plateau=int(plateau[best_sites(y)].sum()), loss_of_era5_list_pct=loss(y500, y), **loss_range(yc[i10], y)))
el = el_all[~plateau[el_all]]                              # sites sought outside the plateau only
rows.append(dict(test="wind at 500 m over the western plateau", case="plateau left out", yield_500m=nat(y500), sites_on_plateau=0, **loss_range(yc[i10], y500)))
el = el_all
errors = pd.DataFrame(rows)
errors.to_csv(tab("reanalysis_error_tests"), index=False)
print(errors.round(1).to_string(index=False))

# ========================================================= E. density criterion ==
# With r = density / 1.225, theta = share of time at rated power, tau = share of time between cut-in
# and rated speed, and kappa = 1 / ((v_r / v_in)^3 - 1):
#   d ln(yield) / d ln(density) = eps = 1 - (theta - kappa tau) / CF,   corrected yield = yield r^eps,
# with eps evaluated at the density sqrt(r) (midpoint rule). The cut-out refers to the true wind speed.
def shares(c, factor, n=3):
    """Capacity factor, time at rated power and time at partial load for speeds times `factor`."""
    a, b = c["cut_in"] ** 3, c["rated"] ** 3
    cf, th, ta = (np.zeros(factor.shape) for _ in range(3))
    for s in range(NSUB):
        x = V3[:, s][None, :, None] * factor[:, None, :] ** 3
        N = (V[:, s] < c["cut_out"])[None, :, None] * H_all
        full = (x >= b) * N
        cf += (np.clip((x ** (n / 3) - a ** (n / 3)) / (b ** (n / 3) - a ** (n / 3)), 0, 1) * N).sum(1) / NSUB
        th += full.sum(1) / NSUB
        ta += ((x >= a) * N - full).sum(1) / NSUB
    return cf / n_all, th / n_all, ta / n_all


def elasticity(c, sh, n=3):
    """Elasticity of the yield with respect to density for an output that rises with the nth power."""
    return n / 3 * (1 - (sh[1] - sh[2] / ((c["rated"] / c["cut_in"]) ** n - 1)) / sh[0])


def weibull_elasticity(x, k, a):
    """Elasticity for a Weibull distribution without cut-out; x = mean speed / rated speed, k = shape,
    a = cut-in / rated speed."""
    A = x / gamma(1 + 1 / k)
    th = np.exp(-(1 / A) ** k)
    ta = np.exp(-(a / A) ** k) - th
    third = A ** 3 * gamma(1 + 3 / k) * (gammainc(1 + 3 / k, (1 / A) ** k) - gammainc(1 + 3 / k, (a / A) ** k))
    cf = (third - a ** 3 * ta) / (1 - a ** 3) + th
    return 1 - (th - ta / (a ** -3 - 1)) / cf


v_std = np.sqrt(np.einsum("b,hbc->hc", (V ** 2).mean(1), H_all) / n_all - v_mean ** 2)
k_wb = hc.weibull_from_moments(v_mean, v_std)[0]
rms = lambda e: 100 * np.sqrt((e ** 2).mean())
CURVES = dict(cfg.curves(), low={"cut_in": 3, "rated": 10, "cut_out": 25}, low8={"cut_in": 3, "rated": 8, "cut_out": 25})
rows, X, EPS, EX, PR, WB, DR = [], [], [], [], [], [], []
for name, c in CURVES.items():
    kap = 1 / ((c["rated"] / c["cut_in"]) ** 3 - 1)
    std, mid = shares(c, np.ones_like(ratio)), shares(c, ratio ** (1 / 6))
    eps = elasticity(c, mid)
    exact, crit = 1 - corrected(c, true_cut_out=True) / hpy / std[0], 1 - ratio ** eps
    ok = np.zeros(ratio.shape, bool)
    ok[:, el] = std[0][:, el] > 0.01                       # cells that produce at least 1 % of rated power
    wb = 1 - ratio ** weibull_elasticity(v_mean * ratio ** (1 / 6) / c["rated"], k_wb, c["cut_in"] / c["rated"])
    d = (exact - crit)[ok]
    rows.append(dict(curve=name, **c, kappa=kap, n=int(ok.sum()), rmse_pp=rms(d), rmse_weibull_pp=rms((exact - wb)[ok]),
                     rmse_density_ratio_pp=rms((exact - 1 + ratio)[ok]),
                     max_error_pp=100 * np.abs(d).max(), r2=1 - (d ** 2).sum() / ((exact[ok] - exact[ok].mean()) ** 2).sum(),
                     ratio_exact_at_speed_over_rated=np.median((v_mean / c["rated"])[ok][np.abs((exact / (1 - ratio))[ok] - 1) < 0.02])))
    X.append((v_mean * ratio ** (1 / 6) / c["rated"])[ok]); EPS.append(eps[ok]); EX.append(exact[ok]); PR.append(crit[ok])
    WB.append((exact - wb)[ok]); DR.append((exact - 1 + ratio)[ok])
X, EPS, EX, PR, WB, DR = map(np.concatenate, (X, EPS, EX, PR, WB, DR))
d = EX - PR
rows.append(dict(curve="all", n=d.size, rmse_pp=rms(d), rmse_weibull_pp=rms(WB), rmse_density_ratio_pp=rms(DR), max_error_pp=100 * np.abs(d).max(),
                 r2=1 - (d ** 2).sum() / ((EX - EX.mean()) ** 2).sum()))
crit_t = pd.DataFrame(rows)
crit_t.to_csv(tab("density_criterion"), index=False)
print(crit_t.round(3).to_string(index=False))
np.savez_compressed(cfg.path("cache_dir") / "density_criterion_cases.npz", x=X.astype(np.float32), eps=EPS.astype(np.float32),
                    exact=EX.astype(np.float32), criterion=PR.astype(np.float32))

kap = 1 / ((ref["rated"] / ref["cut_in"]) ** 3 - 1)        # national means, reference curve
std, mid = shares(ref, np.ones_like(ratio)), shares(ref, ratio ** (1 / 6))
eps, r = 1 - (nat(mid[1]) - kap * nat(mid[2])) / nat(mid[0]), nat(ratio)
natl = pd.DataFrame(dict(height_m=H, density_ratio=r, time_at_rated_pct=100 * nat(std[1]), time_partial_pct=100 * nat(std[2]),
                         energy_at_rated_pct=100 * nat(std[1]) / nat(std[0]), elasticity=eps,
                         penalty_exact_pct=100 * (1 - nat(corrected(ref, true_cut_out=True)) / hpy / nat(std[0])),
                         penalty_criterion_pct=100 * (1 - r ** eps), deficit_pct=100 * (1 - r), speed_over_rated=nat(v_mean) / ref["rated"]))
natl.to_csv(tab("density_criterion_national"), index=False)
print(natl.round(3).to_string(index=False))

def shape_row(name, err, plain, high, y, y0):
    up = [loss(y[a], y[b]) for a in range(4, H.size) for b in range(4, H.size) if a != b]
    return dict(shape=name, n=err.size, rmse_pp=rms(err), max_error_pp=100 * np.abs(err).max(), rmse_density_ratio_pp=rms(plain),
                share_elasticity_above_1_pct=100 * high.mean(), yield_500m=nat(y[i5]), yield_1000m=nat(y[i10]), yield_1500m=nat(y[2]),
                height_of_minimum_m=H[nat(y).argmin()], penalty_500m_pct=100 * (1 - nat(y[i5]) / nat(y0[i5])),
                penalty_1000m_pct=100 * (1 - nat(y[i10]) / nat(y0[i10])), **loss_range(y[i10], y[i5]),
                max_loss_between_2500_and_5000m_pct=max(up),
                **{f"cubic_list_{k}": v for k, v in loss_range(yc[i5], y[i5]).items()})


rows = []                                                  # other shapes of the power curve
for n in (1, 2, 3):                                        # output rises with the nth power, all eleven curves
    err, plain, high = [], [], []
    for c in CURVES.values():
        std, mid = shares(c, np.ones_like(ratio), n), shares(c, ratio ** (1 / 6), n)
        eps, exact = elasticity(c, mid, n), 1 - corrected(c, true_cut_out=True, n=n) / hpy / std[0]
        ok = np.zeros(ratio.shape, bool)
        ok[:, el] = std[0][:, el] > 0.01
        err.append((exact - 1 + ratio ** eps)[ok]); plain.append((exact - 1 + ratio)[ok]); high.append(eps[ok] >= 1)
    err, plain, high = map(np.concatenate, (err, plain, high))
    rows.append(shape_row(f"power {n}", err, plain, high, corrected(ref, n=n), shares(ref, np.ones_like(ratio), n)[0] * hpy))

v1, a, b = 10.0, ref["cut_in"], ref["rated"]               # cubic up to v1, then a straight line of the same slope
c1 = 1 / (v1 ** 3 - a ** 3 + 3 * v1 ** 2 * (b - v1))
P = lambda x: np.where(x < a, 0, np.where(x < v1, c1 * (x ** 3 - a ** 3), np.minimum(1, 1 - 3 * c1 * v1 ** 2 * (b - x))))
D = lambda x: np.where((x < a) | (x >= b), 0, 3 * c1 * x * np.minimum(x, v1) ** 2)       # x dP/dx
std, cor, num, den = (np.zeros_like(ratio) for _ in range(4))
for s in range(NSUB):
    v, on = V[:, s][None, :, None], (V[:, s] < ref["cut_out"])[None, :, None] / NSUB
    x = v * ratio[:, None, :] ** (1 / 6)
    std += (P(v) * on * H_all).sum(1)
    num += (D(x) * on * H_all).sum(1)
    den += (P(x) * on * H_all).sum(1)
    for m in range(12):
        cor += (P(v * (rho_m[m] / hc.RHO_STD)[:, None, :] ** (1 / 3)) * on * hist[m]).sum(1)
eps = num / den / 3                                        # the general form of the elasticity
ok = np.zeros(ratio.shape, bool)
ok[:, el] = (std / n_all)[:, el] > 0.01
rows.append(shape_row("cubic to 10 m/s, then straight", (1 - cor / std - 1 + ratio ** eps)[ok], (1 - cor / std - 1 + ratio)[ok],
                      eps[ok] >= 1, cor / n_all * hpy, std / n_all * hpy))
shape = pd.DataFrame(rows)
shape.to_csv(tab("power_curve_shape"), index=False)
print(shape.round(2).T.to_string())

edges = np.arange(0.2, 1.21, 0.05)
rows = []
for x0, x1 in zip(edges[:-1], edges[1:]):
    s = (X >= x0) & (X < x1)
    if s.sum() >= 200:
        q = np.quantile(EPS[s], (0.05, 0.5, 0.95))
        rows.append(dict(x=(x0 + x1) / 2, n=int(s.sum()), eps_p05=q[0], eps_p50=q[1], eps_p95=q[2],
                         **{f"weibull_k{k}": weibull_elasticity((x0 + x1) / 2, k, ref["cut_in"] / ref["rated"]) for k in (1.6, 2.0, 2.4)}))
bins = pd.DataFrame(rows)
bins.to_csv(tab("density_elasticity_bins"), index=False)
print(bins.round(2).to_string(index=False))
for k in (1.6, 2.0, 2.4):                                  # mean speed / rated speed at which a density ratio is exact
    x = np.linspace(0.25, 0.8, 1101)
    print(f"Weibull shape {k}: elasticity 1 at mean speed / rated speed =",
          {f"{a:.3f}": round(float(x[np.abs(weibull_elasticity(x, k, a) - 1).argmin()]), 3) for a in (4 / 18, 4 / 15, 0.3, 4 / 12, 3 / 8)})

# ================================================= F. the highest-yield sites at 500 m ==
s = best_sites(yc[i5])
days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[:, None]
months = [m - 1 for m in cfg["screening"]["summer_months"]]
energy = pick_(hc.monthly(cube["cf_rho"][:, i5], cube)) * days
share = energy[:, s]
near = [hc.nearest_load_center(la[k], lo[k]) for k in s]
sites = pd.DataFrame(dict(site=np.arange(1, s.size + 1), lat=la[s], lon=lo[s], region=grid.region.ravel()[inside][s],
                          elevation_m=pick_(grid.elev)[s], land_fraction=pick_(grid.lsm)[s], yield_500m=yc[i5][s],
                          p90_500m=np.quantile(ann[:, s], 0.1, axis=0), cov_pct=100 * ann[:, s].std(0, ddof=1) / ann[:, s].mean(0),
                          summer_share_pct=100 * share[months].sum(0) / share.sum(0), area=[area_of(k) for k in s],
                          yield_1000m=yc[i10][s], load_center=[n for n, _ in near], distance_km=[d for _, d in near]))
if tab("candidates_multicriteria").exists():               # cells that the TOPSIS ranking of step 5 selects as well
    c = pd.read_csv(tab("candidates_multicriteria"))
    sites["topsis"] = [bool(((c.lat - x).abs() + (c.lon - y).abs() < 0.01).any()) for x, y in zip(sites.lat, sites.lon)]
sites.to_csv(tab("sites_500m"), index=False)
print(sites.round(1).to_string(index=False))
areas = sites.groupby("area")[["yield_500m", "p90_500m", "yield_1000m", "summer_share_pct", "cov_pct", "distance_km"]].agg(["count", "min", "max"])
areas.columns = [f"{a}_{b}" for a, b in areas.columns]
areas.to_csv(tab("areas_500m"))
print(areas.round(1).T.to_string())

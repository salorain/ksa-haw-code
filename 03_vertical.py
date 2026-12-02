"""Step 3. Vertical structure, height-resolved screening and power-curve sensitivity.

Outputs in outputs/tables: profile_kingdom, profile_regions, exceedance_curves,
threshold_screening, required_altitude, optimal_layer, power_curve_sensitivity,
rated_speed_sweep, weibull_method_bias; outputs/fields/vertical.nc;
outputs/headline_vertical.json.

    python 03_vertical.py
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
ref = cfg.ref()
tab = lambda name: cfg.out("tables", f"{name}.csv")

# ---- long-term fields ------------------------------------------------------------
flh_n = hc.wavg(cube["cf"], ns) * hpy                      # speed only (reference convention)
flh_c = hc.wavg(cube["cf_rho"], ns) * hpy                  # density-corrected
ws, wpd, rho = (hc.wavg(cube[k], ns) for k in ("ws", "wpd", "rho"))
ann_c = hc.annual(cube["cf_rho"], cube, years) * hpy
acc, coords = hc.sum_monthly(cfg, ["n", "s_ws", "s_ws2", "s_t", "s_cf", "hist"])
n = acc["n"]
mean_t = acc["s_t"] / n - 273.15
mws = acc["s_ws"] / n
k_w, c_w = hc.weibull_from_moments(mws, np.sqrt(np.maximum(acc["s_ws2"] / n - mws ** 2, 0.0)))

# ---- Kingdom profile (Table 2) ------------------------------------------------------
rows = []
for i, h in enumerate(H):
    qn = grid.kquant(flh_n[i], [0.05, 0.5, 0.95])
    qc = grid.kquant(flh_c[i], [0.05, 0.25, 0.5, 0.75, 0.95])
    kc = grid.kmean(ann_c[:, i])
    mn, mc = grid.kmean(flh_n[i]), grid.kmean(flh_c[i])
    rows.append(dict(height_m=h, mean_ws=grid.kmean(ws[i]), mean_wpd=grid.kmean(wpd[i]),
                     mean_rho=grid.kmean(rho[i]), mean_T_C=grid.kmean(mean_t[i]),
                     weibull_k=grid.kmean(k_w[i]),
                     flh_nominal_mean=mn, flh_nominal_p05=qn[0], flh_nominal_p50=qn[1], flh_nominal_p95=qn[2],
                     flh_corrected_mean=mc, flh_corrected_p05=qc[0], flh_corrected_p25=qc[1],
                     flh_corrected_p50=qc[2], flh_corrected_p75=qc[3], flh_corrected_p95=qc[4],
                     flh_corrected_max_eligible=np.nanmax(np.where(grid.eligible, flh_c[i], np.nan)),
                     density_penalty_pct=100 * (1 - mc / mn),
                     interannual_cov_pct_kingdom=100 * kc.std(ddof=1) / kc.mean()))
prof = pd.DataFrame(rows)
prof.to_csv(tab("profile_kingdom"), index=False)

# ---- regional profiles (Figure 5a) ----------------------------------------------------
rr = []
for name in grid.region_names:
    s = (grid.region == name) & grid.inside
    a = grid.area[s]
    for var, f in (("corrected", flh_c), ("nominal", flh_n)):
        rr.append(dict(region=name, variant=var, area_km2=a.sum(),
                       **{f"h{h}": (f[i][s] * a).sum() / a.sum() for i, h in enumerate(H)}))
pd.DataFrame(rr).to_csv(tab("profile_regions"), index=False)

# ---- supply curves and threshold screening (Figure 6, Table 3) ----------------------------
ex = pd.DataFrame([dict(variant=var, height_m=h, threshold_h=t,
                        pct_area=100 * grid.w[f[i] >= t].sum(), area_km2=grid.area[f[i] >= t].sum())
                   for var, f in (("nominal", flh_n), ("corrected", flh_c))
                   for i, h in enumerate(H) for t in range(250, 5501, 250)])
ex.to_csv(tab("exceedance_curves"), index=False)
scr = ex[ex.threshold_h.isin([2000, 3000, 4000])].pivot_table(
    index=["variant", "height_m"], columns="threshold_h", values="pct_area").reset_index()
scr.to_csv(tab("threshold_screening"), index=False)

# ---- lowest layer that reaches a yield target (Figure 7, Table 4) ---------------------------
req, req_rows = {}, []
for t in cfg["screening"]["yield_targets_h"]:
    ok = flh_c >= t
    first = np.where(ok.any(0), H[np.argmax(ok, axis=0)], np.nan)
    req[t] = first
    req_rows += [dict(target_h=t, required_height_m=h, pct_area=100 * grid.w[first == h].sum()) for h in H]
    req_rows.append(dict(target_h=t, required_height_m="not reached <= 5000",
                         pct_area=100 * grid.w[np.isnan(first) & grid.inside].sum()))
pd.DataFrame(req_rows).to_csv(tab("required_altitude"), index=False)

# ---- best layer under an operating ceiling, fixed and chosen each calendar month ------------
mc_c = hc.monthly(cube["cf_rho"], cube)                    # (12, height, lat, lon)
mw = np.array([ns[cube["month"] == m].sum() for m in range(1, 13)], float)
mw /= mw.sum()
best_rows, fields = [], {}
for cap in cfg["screening"]["operating_ceilings_m"]:
    k = int((H <= cap).sum())
    b = np.nanargmax(flh_c[:k], axis=0)
    fixed = np.nanmax(flh_c[:k], axis=0)
    adapt = np.tensordot(mw, np.nanmax(mc_c[:, :k], axis=1), axes=(0, 0)) * hpy
    row = dict(ceiling_m=cap, kingdom_mean_flh_fixed=grid.kmean(fixed),
               kingdom_mean_flh_monthly_adaptive=grid.kmean(adapt),
               adaptive_gain_pct=100 * (grid.kmean(adapt) / grid.kmean(fixed) - 1))
    row.update({f"pct_area_best_{H[i]}m": 100 * grid.w[b == i].sum() for i in range(k)})
    best_rows.append(row)
    fields[f"best_flh_cap{cap}"] = (("latitude", "longitude"), fixed)
    fields[f"best_height_cap{cap}"] = (("latitude", "longitude"), H[b].astype(float))
pd.DataFrame(best_rows).to_csv(tab("optimal_layer"), index=False)

# ---- power-curve sensitivity (Table 10) and rated-speed sweep ---------------------------------
curves = list(coords["curve"])
pc = []
for ic, cname in enumerate(curves):
    c = cfg.curves()[cname]
    flh = acc["s_cf"][ic] / n * hpy
    pc.append(dict(curve=cname, **c, **{f"kingdom_mean_h{h}": grid.kmean(flh[i]) for i, h in enumerate(H)}))
pc = pd.DataFrame(pc)
r0 = pc[pc.curve == cfg["analysis"]["reference_curve"]].iloc[0]
for h in H:
    pc[f"delta_pct_h{h}"] = 100 * (pc[f"kingdom_mean_h{h}"] / r0[f"kingdom_mean_h{h}"] - 1)
pc.to_csv(tab("power_curve_sensitivity"), index=False)

hist = acc["hist"]                                          # (height, bin, lat, lon)
bw = cfg["analysis"]["hist_bin_width"]
centers = coords["bin_lower"] + 0.5 * bw
sweep = []
for vr in np.arange(8.0, 18.5, 1.0):
    cf = np.tensordot(hc.normalized_power(centers, ref["cut_in"], vr, ref["cut_out"]), hist, axes=(0, 1)) \
        / hist.sum(axis=1)
    sweep.append(dict(rated_ms=vr, **{f"kingdom_mean_h{h}": grid.kmean(cf[i]) * hpy for i, h in enumerate(H)}))
pd.DataFrame(sweep).to_csv(tab("rated_speed_sweep"), index=False)

# ---- bias of the Weibull method used by the reference framework ---------------------------------
v = np.arange(0.025, 60, 0.05)
pv = hc.normalized_power(v, ref["cut_in"], ref["rated"], ref["cut_out"])
wb = []
for i, h in enumerate(H):
    kk, cc = k_w[i][grid.inside], c_w[i][grid.inside]
    cfw = (hc.weibull_pdf(v[None], kk[:, None], cc[:, None]) * pv[None]).sum(1) * 0.05
    bias = 100 * (cfw * hpy / flh_n[i][grid.inside] - 1)
    q = hc.wquantile(bias, grid.w[grid.inside], [0.05, 0.5, 0.95])
    wb.append(dict(height_m=h, weibull_bias_pct_p05=q[0], weibull_bias_pct_median=q[1], weibull_bias_pct_p95=q[2]))
pd.DataFrame(wb).to_csv(tab("weibull_method_bias"), index=False)

# ---- gridded fields and headline numbers ------------------------------------------------------------
HLL = ("height", "latitude", "longitude")
fields.update(flh_nominal=(HLL, flh_n), flh_corrected=(HLL, flh_c), mean_ws=(HLL, ws),
              mean_rho=(HLL, rho), density_penalty_pct=(HLL, 100 * (1 - flh_c / flh_n)))
fields.update({f"required_height_{t}h": (("latitude", "longitude"), f) for t, f in req.items()})
xr.Dataset({k: (d, np.asarray(a, np.float32)) for k, (d, a) in fields.items()},
           coords={"height": H, "latitude": grid.lat, "longitude": grid.lon}).to_netcdf(cfg.out("fields", "vertical.nc"))
pe = lambda var, h, t: float(ex[(ex.variant == var) & (ex.height_m == h) & (ex.threshold_h == t)].pct_area.iloc[0])
hc.save_json(cfg.out("headline_vertical.json"), dict(
    kingdom_area_km2=grid.area.sum(), n_cells=int(grid.inside.sum()), n_eligible=int(grid.eligible.sum()),
    flh_corrected_mean=dict(zip(H.tolist(), prof.flh_corrected_mean)),
    flh_nominal_mean=dict(zip(H.tolist(), prof.flh_nominal_mean)),
    density_penalty_pct=dict(zip(H.tolist(), prof.density_penalty_pct)),
    pct_area_corrected_ge3000={int(h): pe("corrected", h, 3000) for h in H},
    pct_area_nominal_ge3000={int(h): pe("nominal", h, 3000) for h in H},
    optimal_layer=best_rows))
print(prof[["height_m", "mean_ws", "mean_rho", "flh_nominal_mean", "flh_corrected_mean", "density_penalty_pct"]]
      .round(2).to_string(index=False))

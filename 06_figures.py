"""Step 6. Plain versions of the main figures from the tables and fields of steps 3-5.

The journal figures were drawn with the same data and a more detailed layout
(hillshading, region outlines, cities, scale bars); these versions are meant for
checking and reuse.

    python 06_figures.py       # writes outputs/figures/*.png
"""
import json

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

import haw_core as hc

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

cfg = hc.load_config()
grid = hc.Grid(cfg)
T = lambda name: pd.read_csv(cfg.out("tables", f"{name}.csv"))
F = lambda name: xr.open_dataset(cfg.out("fields", f"{name}.nc"))
hs = int(cfg["analysis"]["series_heights_m"][0])
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(cfg.out("figures", f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def ksa_map(ax, field, title, **kw):
    f = np.where(grid.inside, field, np.nan)
    m = ax.pcolormesh(grid.lon, grid.lat, f, shading="nearest", **kw)
    ax.set_title(title)
    ax.set_aspect(1 / np.cos(np.radians(24)))
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return m


# Figure 3: vertical profile of speed and yield
p = T("profile_kingdom")
fig, ax = plt.subplots(1, 2, figsize=(6.5, 3), sharey=True)
ax[0].plot(p.mean_ws, p.height_m, "o-", c="k")
ax[0].set(xlabel="Mean wind speed (m s$^{-1}$)", ylabel="Height above ground (m)")
ax[1].fill_betweenx(p.height_m, p.flh_corrected_p05, p.flh_corrected_p95, color="tab:orange", alpha=0.2)
ax[1].plot(p.flh_nominal_mean, p.height_m, "o--", c="grey", label="speed only")
ax[1].plot(p.flh_corrected_mean, p.height_m, "o-", c="tab:orange", label="density-corrected")
ax[1].set(xlabel="Annual full-load hours (h)")
ax[1].legend(frameon=False)
save(fig, "fig03_vertical_profile")

# Figure 4: density-corrected FLH maps at the eight heights
v = F("vertical")
fig, axs = plt.subplots(2, 4, figsize=(7.5, 4))
for ax, h in zip(axs.ravel(), v.height.values):
    m = ksa_map(ax, v.flh_corrected.sel(height=h).values, f"{int(h)} m", vmin=0, vmax=4500, cmap="viridis")
fig.colorbar(m, ax=axs, shrink=0.7, label="Density-corrected FLH (h)")
save(fig, "fig04_flh_maps")

# Figure 6: supply curves
ex = T("exceedance_curves")
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
for a, var in zip(ax, ("nominal", "corrected")):
    for h in (500, 1000, 2000, 3000, 5000):
        s = ex[(ex.variant == var) & (ex.height_m == h)]
        a.plot(s.threshold_h, s.pct_area, label=f"{h} m")
    a.axvline(3000, c="grey", lw=0.6), a.axvline(4000, c="grey", lw=0.6)
    a.set(xlabel="Yield threshold (h)", title="speed only" if var == "nominal" else "density-corrected")
ax[0].set_ylabel("Share of Kingdom area (%)")
ax[1].legend(frameon=False)
save(fig, "fig06_supply_curves")

# Figure 7: best yield <= 1,000 m and the lowest layer reaching 2,000 h and 3,000 h
fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.6))
m0 = ksa_map(axs[0], v["best_flh_cap1000"].values, "FLH, best layer <= 1,000 m", cmap="viridis")
fig.colorbar(m0, ax=axs[0], shrink=0.7)
for a, t in zip(axs[1:], (2000, 3000)):
    m1 = ksa_map(a, v[f"required_height_{t}h"].values, f"Lowest layer for {t} h", cmap="magma_r", vmin=500, vmax=5000)
fig.colorbar(m1, ax=axs[1:], shrink=0.7, label="m")
save(fig, "fig07_required_altitude")

# Figure 8a: month x local hour capacity factor at the series height
d = T(f"diurnal_month_hour_cf_{hs}m").set_index("month")
fig, ax = plt.subplots(figsize=(3.5, 2.8))
m = ax.pcolormesh(np.arange(d.shape[1]), d.index, 100 * d.values, shading="nearest", cmap="viridis")
ax.set_xticks(range(d.shape[1]), [c[:2] for c in d.columns])
ax.set(xlabel="Local hour", ylabel="Month")
fig.colorbar(m, label="Capacity factor (%)")
save(fig, "fig08a_diurnal")

# Figure 9a: anomaly of the Kingdom-mean annual yield
a = T("annual_kingdom_flh_corrected").set_index("year")
fig, ax = plt.subplots(figsize=(4.5, 2.6))
for h in ("h500", "h1000", "h3000", "h5000"):
    ax.plot(a.index, 100 * (a[h] / a[h].mean() - 1), "o-", ms=2.5, label=h[1:] + " m")
ax.axhline(0, c="grey", lw=0.6)
ax.set(ylabel="Anomaly of annual FLH (%)")
ax.legend(frameon=False, ncol=2)
save(fig, "fig09a_annual_anomaly")

# Figure 10a,b: correlation against distance and portfolio duration curves
c = T(f"correlation_vs_distance_{hs}m")
du = T(f"portfolio_duration_curves_{hs}m")
hj = json.load(open(cfg.out("headline_complementarity.json")))
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8))
for name in ("3-hourly, seasonal and diurnal cycle removed", "daily mean, seasonal cycle removed"):
    s = c[c.series == name]
    ax[0].fill_between(s.d_mid_km, s.r_p25, s.r_p75, alpha=0.2)
    ax[0].plot(s.d_mid_km, s.r_median, label=f"{name.split(',')[0]} (L = {hj[name]['efolding_length_km']:.0f} km)")
ax[0].set(xlabel="Distance (km)", ylabel="Correlation of anomalies")
ax[0].legend(frameon=False)
for col in du.columns[1:]:
    ax[1].plot(du.exceedance_pct, 100 * du[col], label=col)
ax[1].set(xlabel="Time exceeded (%)", ylabel="Aggregate output (% of rated)")
ax[1].legend(frameon=False, fontsize=6)
save(fig, "fig10_complementarity")

# Figure 11a: candidate sites on the near-term yield
cand = T("candidates_multicriteria")
fig, ax = plt.subplots(figsize=(4.5, 3.5))
m = ksa_map(ax, v["best_flh_cap1000"].values, "Candidate sites (best layer <= 1,000 m)", cmap="Greys")
for t, mk in zip(("Tier 1", "Tier 2", "Tier 3"), ("*", "o", "^")):
    s = cand[cand.tier == t]
    ax.scatter(s.lon, s.lat, marker=mk, s=30, label=t, zorder=3)
for _, r in cand.iterrows():
    ax.annotate(r.site[1:], (r.lon, r.lat), fontsize=5, xytext=(2, 2), textcoords="offset points")
ax.legend(frameon=False, loc="lower left")
fig.colorbar(m, shrink=0.7, label="FLH (h)")
save(fig, "fig11_candidates")
print("figures written to", cfg.out("figures", ""))

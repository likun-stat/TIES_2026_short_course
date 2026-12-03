"""Shared data, EOFs, and plotting helpers for the TIES 2026 slides."""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.size": 14})

# This file lives in <root>/python/, so the project root is one level up
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


# ---------------------------------------------------------------- data
def load_anomaly(name):
    with xr.open_dataset(DATA_DIR / name) as ds:
        da = ds["sst_anomaly"].load()
    return da.transpose("time", "latitude", "longitude")


train = load_anomaly("era5_sst_1979_2025_anomaly_1deg.nc")   # 1979-01 to 2025-12
test = load_anomaly("era5_sst_2026_anomaly_1deg.nc")         # 2026-01 to 2026-10
sst_anom = train

ocean = ~train.isnull().all("time")   # land is NaN at every time
T = train.sizes["time"]

# ---------------------------------------------------------------- EOFs
X_train = train.values[:, ocean.values].astype("float64")   # (T, m)
X_test = test.values[:, ocean.values].astype("float64")
mu = X_train.mean(axis=0)
Xc = X_train - mu

U, s, Vt = np.linalg.svd(Xc, full_matrices=False)

# Sign convention: largest-magnitude loading in each EOF is positive
idx = np.abs(Vt).argmax(axis=1)
Vt = Vt * np.sign(Vt[np.arange(Vt.shape[0]), idx])[:, None]

lam = s**2 / (T - 1)
var_frac = lam / lam.sum()
cum_var = np.cumsum(var_frac)
sd_s = np.sqrt((Xc**2).mean(axis=0))

# ------------------------------------------------------------- Niño 3.4
# Box: 5N-5S, 170W-120W (= 190E-240E on the 0-360 longitude scale)
N, S, W, E = 5, -5, 190, 240


# ------------------------------------------------- empirical means
# Spatial mean mu_hat(s_i): average over time at each cell (length m).
# `mu` above is already this vector; this is the same thing on the grid for plotting.
mu_s_map = train.mean("time")
# Temporal mean mu_hat_t: average over space at each time (length T), unweighted as on the slide
mu_t = train.mean(("latitude", "longitude"))


# ------------------------------------------------- reference cell
def center_cell(lat0=(N + S) / 2, lon0=(W + E) / 2):
    """Nearest ocean grid cell to the center of the Niño 3.4 box.

    Returns (column index into the masked (T, m) arrays, lat, lon)."""
    lat, lon = train.latitude.values, train.longitude.values
    i, j = np.abs(lat - lat0).argmin(), np.abs(lon - lon0).argmin()
    flat = i * len(lon) + j
    ocean_flat = np.flatnonzero(ocean.values.ravel())   # same C order as X_train's mask
    k = np.searchsorted(ocean_flat, flat)
    if k >= len(ocean_flat) or ocean_flat[k] != flat:
        raise ValueError(f"Cell at ({lat[i]}, {lon[j]}) is land")
    return k, float(lat[i]), float(lon[j])


K_REF, LAT_REF, LON_REF = center_cell()


# ------------------------------------------------- empirical covariance
def empirical_cov(tau=0, cols=None):
    """Empirical lag-tau covariance C^(tau)(s_i, s_k) = 1/(T-tau) * sum_j Zc_{t_j}(s_i) Zc_{t_j - tau}(s_k).

    cols: indices k of the second location. None gives the full (m, m) matrix,
    which is ~700 MB for this grid, so avoid it unless you need it."""
    A = Xc[tau:]                 # Z_{t_j},        j = tau+1..T
    B = Xc[:T - tau]             # Z_{t_j - tau}
    if cols is not None:
        B = B[:, cols]
    return A.T @ B / (T - tau)


def area_mean(da):
    """Area-weighted (cos latitude) mean over the box; land NaNs are skipped."""
    w = np.cos(np.deg2rad(da.latitude))
    return da.weighted(w).mean(("latitude", "longitude"))


# Latitude is stored north to south, hence slice(N, S). train ends in Dec 2025.
nino34 = area_mean(train.sel(latitude=slice(N, S), longitude=slice(W, E))).load()


# ------------------------------------------------------------- plotting

def add_coast(ax, color="black", lw=0.8):
    """Outline land by contouring the ocean mask at the ocean/land boundary."""
    ax.contour(train.longitude.values, train.latitude.values,
               ocean.values.astype(float), levels=[0.5],
               colors=color, linewidths=lw, zorder=4)



def plot_sst_anom(da, date, limit=4.0, show_box=True, label=None, figsize=(12, 4.8)):
    """SST anomaly map for one month, optionally with the Niño 3.4 box."""
    anom = da.sel(time=pd.Timestamp(date), method="nearest")

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("#e6e6e6")          # land (NaN) shows as light grey
    add_coast(ax)
    anom.plot(
        ax=ax, x="longitude", y="latitude",
        cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True,
        cbar_kwargs={"label": "SST anomaly (°C)", "shrink": 0.85, "pad": 0.02},
    )

    if show_box:
        ax.add_patch(Rectangle((W, S), E - W, N - S, fill=False,
                               edgecolor="black", linewidth=2, zorder=5))
        ax.text((W + E) / 2, N + 1.5, "Niño 3.4", ha="center", va="bottom",
                fontsize=13, fontweight="bold", zorder=5)

    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("")
    title = f"SST anomaly, {pd.Timestamp(anom.time.values):%Y-%m}"
    if label:
        title += f" ({label})"
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_nino_index(nino=nino34, figsize=(14, 4.5)):
    """Niño 3.4 index as monthly bars, with El Niño / La Niña phase labels."""
    WARM, COOL = "#d1495b", "#2e74b5"
    GRID, TEXT = "#d9d9d9", "#333333"
    times = nino["time"].values
    vals = nino.values

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhspan(-0.5, 0.5, color="#888888", alpha=0.10, linewidth=0, zorder=0)
    ax.bar(times, vals, width=np.timedelta64(30, "D"), align="edge",
           color=np.where(vals >= 0, WARM, COOL), linewidth=0)

    ax.axhline(0, color=TEXT, linewidth=0.8)
    for y in (-0.5, 0.5):
        ax.axhline(y, color="#888888", linewidth=0.8, linestyle=(0, (4, 4)), zorder=1)

    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")

    ylim = np.ceil(np.abs(vals).max())
    ax.set_ylim(-ylim, ylim)
    ax.set_yticks(np.arange(-ylim, ylim + 1, 1))

    t_end = times[-1] + np.timedelta64(30, "D")
    ax.set_xlim(np.datetime64("1979-01-01"), t_end)
    tick_years = [1979] + list(range(1985, 2026, 5))
    ax.set_xticks(np.array([f"{y}-01-01" for y in tick_years], dtype="datetime64[D]"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.YearLocator())

    tf = ax.get_yaxis_transform()
    ax.text(1.012, (0.5 + ylim) / 2, "El Niño", transform=tf, color=WARM,
            fontsize=12, fontweight="bold", va="center", ha="left")
    ax.text(1.012, 0, "Neutral", transform=tf, color="#666666",
            fontsize=12, fontweight="bold", va="center", ha="left")
    ax.text(1.012, -(0.5 + ylim) / 2, "La Niña", transform=tf, color=COOL,
            fontsize=12, fontweight="bold", va="center", ha="left")

    ax.tick_params(colors=TEXT, length=3)
    ax.tick_params(axis="x", which="minor", length=2)
    ax.set_ylabel("SST anomaly (°C)", color=TEXT)

    ax.set_title("Niño 3.4 index", loc="left", fontsize=16, fontweight="bold",
                 color=TEXT, pad=26)
    first, last = pd.Timestamp(times[0]), pd.Timestamp(times[-1])
    ax.text(0, 1.015,
            f"ERA5 monthly SST anomalies (1° grid), {first:%B %Y} to {last:%B %Y}",
            transform=ax.transAxes, fontsize=11, color="#666666", va="bottom")

    fig.subplots_adjust(left=0.06, right=0.91, top=0.82, bottom=0.12)
    return fig


def plot_eof(k=0, width=14, ts_ratio=0.3, figsize=None, standardize=True):
    """Spatial EOF k+1 (top) and its PC time series (bottom), same width, no legend."""
    sd = np.sqrt(lam[k]) if standardize else 1.0   # SD of the training PC

    eof_map = np.full(ocean.shape, np.nan)
    eof_map[ocean.values] = Vt[k] * sd
    pc_train = (Xc @ Vt[k]) / sd
    pc_test = ((X_test - mu) @ Vt[k]) / sd
    vmax = np.nanmax(np.abs(eof_map))

    lon, lat = train.longitude.values, train.latitude.values
    map_aspect = np.ptp(lat) / np.ptp(lon)
    if figsize is None:
        figsize = (width, width * (map_aspect + ts_ratio) + 1.5)

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.025],
                          height_ratios=[map_aspect, ts_ratio])
    ax_map = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax_ts = fig.add_subplot(gs[1, 0])

    im = ax_map.pcolormesh(lon, lat, eof_map, cmap="RdBu_r",
                           vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
    ax_map.set_facecolor("#e6e6e6")
    add_coast(ax_map)
    ax_map.set_aspect("equal")
    ax_map.set(xlabel="Longitude", ylabel="Latitude",
               title=f"Spatial EOF {k + 1} ({100 * var_frac[k]:.1f}% of variance)")
    fig.colorbar(im, cax=cax, label="°C per 1 SD of PC" if standardize else "Loading")

    ax_ts.plot(train.time.values, pc_train, lw=0.9, color="C0")
    ax_ts.plot(test.time.values, pc_test, lw=1.8, color="C3", ls=(0, (2, 1.5)))
    ax_ts.axhline(0, color="k", lw=0.5)
    ax_ts.set_xlim(train.time.values[0], test.time.values[-1])
    ax_ts.set(xlabel="Year",
              ylabel=f"PC {k + 1}" + (" (standardized)" if standardize else ""),
              title=f"Temporal EOF (PC {k + 1})")
    return fig


def _eof_parts(k, standardize=True):
    """Map (lat x lon), training PC, and 2026 PC for EOF k+1."""
    sd = np.sqrt(lam[k]) if standardize else 1.0
    field = np.full(ocean.shape, np.nan)
    field[ocean.values] = Vt[k] * sd
    return field, (Xc @ Vt[k]) / sd, ((X_test - mu) @ Vt[k]) / sd


def plot_eof_maps(ks=range(4), ncols=2, standardize=True, shared_scale=True,
                  width=14, figsize=None):
    """Grid of spatial EOF maps. shared_scale=True uses one color scale and one
    colorbar, so the maps are directly comparable."""
    ks = list(ks)
    nrows = int(np.ceil(len(ks) / ncols))
    lon, lat = train.longitude.values, train.latitude.values
    map_aspect = np.ptp(lat) / np.ptp(lon)
    if figsize is None:
        panel_h = (width / ncols) * map_aspect + 0.9   # + room for titles/labels
        figsize = (width, nrows * panel_h + 0.5)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                             constrained_layout=True)
    flat = axes.ravel()
    for ax in flat[len(ks):]:
        ax.set_visible(False)

    fields = [_eof_parts(k, standardize)[0] for k in ks]
    gmax = max(np.nanmax(np.abs(f)) for f in fields)
    label = "°C per 1 SD of PC" if standardize else "Loading"

    for i, (ax, k, f) in enumerate(zip(flat, ks, fields)):
        vmax = gmax if shared_scale else np.nanmax(np.abs(f))
        im = ax.pcolormesh(lon, lat, f, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           shading="auto", rasterized=True)
        ax.set_facecolor("#e6e6e6")
        add_coast(ax)
        ax.set_aspect("equal")
        ax.set_title(f"EOF {k + 1} ({100 * var_frac[k]:.1f}%)")
        if i // ncols == nrows - 1 or i + ncols >= len(ks):
            ax.set_xlabel("Longitude (°E)")
        if i % ncols == 0:
            ax.set_ylabel("Latitude (°N)")
        if not shared_scale:
            fig.colorbar(im, ax=ax, shrink=0.85, label=label)
    if shared_scale:
        fig.colorbar(im, ax=list(flat[:len(ks)]), shrink=0.8, pad=0.02, label=label)
    return fig


def plot_eof_pcs(ks=range(4), standardize=True, width=14, row_height=1.7, figsize=None):
    """Stacked PC time series for several EOFs (2026 dashed), sharing the x-axis."""
    ks = list(ks)
    if figsize is None:
        figsize = (width, row_height * len(ks) + 0.8)
    fig, axes = plt.subplots(len(ks), 1, figsize=figsize, sharex=True,
                             squeeze=False, constrained_layout=True)
    for ax, k in zip(axes.ravel(), ks):
        _, pc_train, pc_test = _eof_parts(k, standardize)
        ax.plot(train.time.values, pc_train, lw=0.9, color="C0")
        ax.plot(test.time.values, pc_test, lw=1.8, color="C3", ls=(0, (2, 1.5)))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel(f"PC {k + 1}")
    axes.ravel()[0].set_xlim(train.time.values[0], test.time.values[-1])
    axes.ravel()[-1].set_xlabel("Year")
    return fig


def plot_scree(K=30, p=None, figsize=(14, 4.5)):
    """Scree plot (log scale, with error bars) and cumulative variance for the first K EOFs.

    If p is given, mark that number of retained EOFs on both panels.
    """
    k = np.arange(1, K + 1)

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)

    # Error bars: North et al. (1982) rule of thumb, lambda * sqrt(2 / T)
    axes[0].errorbar(k, var_frac[:K], yerr=var_frac[:K] * np.sqrt(2 / T),
                     fmt="o-", ms=4)
    axes[0].set_yscale("log")
    axes[0].set(xlabel="EOF", ylabel="Fraction of variance", title="Scree plot")

    axes[1].plot(k, cum_var[:K], "o-", ms=4)
    axes[1].set(xlabel="Number of EOFs", ylabel="Cumulative variance",
                title="Cumulative variance")
    axes[1].grid(alpha=0.3)

    if p is not None:
        for ax in axes:
            ax.axvline(p, color="C3", ls="--", lw=1.2)
        axes[1].annotate(
            f"p = {p}: {100 * cum_var[p - 1]:.1f}% of variance",
            xy=(p, cum_var[p - 1]), xytext=(15, -35), textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color="C3"), color="C3",
            fontsize=13, fontweight="bold",
        )
    return fig


def plot_empirical_means(width=14, ts_ratio=0.3, figsize=None,
                         map_title=None, ts_title=None):
    """Empirical spatial mean map (top) and temporal mean series (bottom).

    map_title, ts_title: custom titles. None = default, "" = no title."""
    lon, lat = train.longitude.values, train.latitude.values
    map_aspect = np.ptp(lat) / np.ptp(lon)
    if figsize is None:
        figsize = (width, width * (map_aspect + ts_ratio) + 1.5)

    if map_title is None:
        map_title = r"Empirical spatial mean $\hat{\mu}(s)$ (average over time)"
    if ts_title is None:
        ts_title = r"Empirical temporal mean $\hat{\mu}_t$ (average over space)"

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.025],
                          height_ratios=[map_aspect, ts_ratio])
    ax_map = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax_ts = fig.add_subplot(gs[1, 0])

    vmax = float(np.nanmax(np.abs(mu_s_map.values)))
    im = ax_map.pcolormesh(lon, lat, mu_s_map.values, cmap="RdBu_r",
                           vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
    ax_map.set_facecolor("#e6e6e6")
    add_coast(ax_map)
    ax_map.set_aspect("equal")
    ax_map.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)", title=map_title)
    fig.colorbar(im, cax=cax, label="SST anomaly (°C)")

    ax_ts.plot(train.time.values, mu_t.values, lw=0.9, color="C0")
    ax_ts.axhline(0, color="k", lw=0.5)
    ax_ts.set_xlim(train.time.values[0], train.time.values[-1])
    ax_ts.set(xlabel="Year", ylabel="SST anomaly (°C)", title=ts_title)
    return fig


def plot_cov_map(tau=0, kind="corr", figsize=(12, 4.8), title=None):
    """Lag-tau covariance (or correlation) between every cell and the center of Niño 3.4.

    kind: "corr" (default, scaled to [-1, 1]) or "cov" (in °C^2).
    title: custom title. None = default, "" = no title."""
    c = empirical_cov(tau, cols=[K_REF])[:, 0]       # C^(tau)(s_i, s_ref)
    if kind == "corr":
        c = c / (sd_s * sd_s[K_REF])
        vmax, label = 1.0, "Correlation"
    else:
        vmax, label = float(np.abs(c).max()), "Covariance (°C²)"

    field = np.full(ocean.shape, np.nan)
    field[ocean.values] = c

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("#e6e6e6")
    add_coast(ax)
    im = ax.pcolormesh(train.longitude, train.latitude, field, cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, label=label)

    ax.add_patch(Rectangle((W, S), E - W, N - S, fill=False,
                           edgecolor="black", linewidth=2, zorder=5))
    ax.plot(LON_REF, LAT_REF, marker="*", ms=16, mfc="gold", mec="black", zorder=6)

    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    if title is None:
        name = "correlation" if kind == "corr" else "covariance"
        title = (f"Lag-{tau} {name} with the center of Niño 3.4 "
                 f"({LAT_REF:.1f}°N, {LON_REF:.1f}°E)")
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return fig